#!/usr/bin/env python3
"""Audit prepared nine-source beta/shape contracts for motion pretraining.

This is a read-only audit of immutable prepared data. It does not rewrite beta,
fit a new shape, infer beta from future frames, or certify physical GT accuracy.
Headers are inspected for every sequence; bounded per-side/split samples check
the actual stored beta and differentiable codec's root preservation. Source
provenance, rather than a guessed dataset default, determines left shape fix.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile


EXPECTED_REQUESTED_FIX = {
    "oakink2": False, "hot3d": True, "umetrack": True, "dexycb": False,
    "arctic": False, "interhand": True, "taco": False,
    "gigahands": False, "ho3d": False,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mano-models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-sequences-per-group", type=int, default=1,
                        help="bounded samples per dataset/split/handedness")
    parser.add_argument("--header-workers", type=int, default=8,
                        help="bounded concurrent metadata/header reads; no full arrays")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.sample_sequences_per_group < 1:
        parser.error("sample-sequences-per-group must be positive")
    if args.header_workers < 1:
        parser.error("header-workers must be positive")
    script_sha256 = sha256(Path(__file__))
    audit_started = time.monotonic()

    import numpy as np
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from handloop.data.trajectory import _read_manifest, _load_arrays, _npy_shape
    from handloop.data.meta_mano import MANOReferenceDecoder
    from handloop.visual.codec import MANOStateCodec

    torch.set_num_threads(2)
    metadata, entries = _read_manifest(args.manifest)
    leaf_paths = sorted({entry["source_manifest"] for entry in entries})
    leaves = {path: json.loads(Path(path).read_text()) for path in leaf_paths}
    live_assets = {side: sha256(args.mano_models / f"MANO_{side.upper()}.pkl")
                   for side in ("left", "right")}
    reference = MANOReferenceDecoder(args.mano_models, device=args.device,
                                     fix_left_shapedirs=True)
    meta_applied = reference.provenance()["left_shapedirs_fix_applied"]
    codecs = {fixed: MANOStateCodec(args.mano_models / "MANO_RIGHT.pkl",
                                  args.mano_models / "MANO_LEFT.pkl",
                                  left_shapedirs_fix=fixed).to(args.device)
              for fixed in (False, True)}
    errors, leaf_reports = [], []
    applied_by_leaf = {}
    for path, leaf in leaves.items():
        dataset = str(leaf.get("dataset", ""))
        if dataset not in EXPECTED_REQUESTED_FIX:
            errors.append(f"Unknown dataset in leaf {path}: {dataset}")
            continue
        requested = EXPECTED_REQUESTED_FIX[dataset]
        conventions = leaf.get("source_convention", leaf.get("source_conventions", {}))
        if "left_shapedirs_fix" in conventions and conventions["left_shapedirs_fix"] != requested:
            errors.append(f"{path}: source convention differs from audited preparer")
        provenance = leaf.get("decoder_provenance")
        if provenance is None and dataset == "oakink2":
            # Oak records shared-asset roundtrip provenance per sequence.
            candidates = [entry.get("fk_roundtrip", {}).get("decoder_provenance")
                          for entry in entries if entry["source_manifest"] == path]
            provenance = next((candidate for candidate in candidates if candidate), None)
        if provenance is None:
            errors.append(f"{path}: no decoder provenance to verify actual shape convention")
            continue
        if provenance.get("left_shapedirs_fix_requested") != requested:
            errors.append(f"{path}: requested fix differs from audited preparer")
        applied = provenance.get("left_shapedirs_fix_applied")
        if not isinstance(applied, bool):
            errors.append(f"{path}: missing bool left_shapedirs_fix_applied")
            continue
        expected_applied = bool(requested and meta_applied)
        if applied != expected_applied:
            errors.append(f"{path}: actual fix differs with current licensed assets")
        for side, fingerprint in live_assets.items():
            saved = provenance.get("assets", {}).get(side, {}).get("sha256")
            if saved != fingerprint:
                errors.append(f"{path}: {side} asset SHA differs: {saved} / {fingerprint}")
        applied_by_leaf[path] = applied
        leaf_reports.append({"path": path, "sha256": sha256(path), "dataset": dataset,
                             "source_revision": leaf.get("source_revision"),
                             "shape_policy": leaf.get("shape", leaf.get("shape_policy")),
                             "source_conventions": conventions,
                             "requested_left_fix": requested, "applied_left_fix": applied,
                             "source_asset_sha256": {side: value.get("sha256") for side, value in
                                                      provenance.get("assets", {}).items()}})

    def headers(path):
        if path.is_dir():
            result = {}
            for key in ("state", "beta", "beta_valid"):
                p = path / f"{key}.npy"
                if p.is_file():
                    with p.open("rb") as stream:
                        result[key] = list(_npy_shape(stream))
            return result
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            result = {}
            for key in ("state", "beta", "beta_valid"):
                if f"{key}.npy" in names:
                    with archive.open(f"{key}.npy") as stream:
                        result[key] = list(_npy_shape(stream))
            return result

    counts, beta_storage = Counter(), defaultdict(Counter)
    selection = defaultdict(list)
    header_started = time.monotonic()
    headers_checked = 0
    # ThreadPoolExecutor.map preserves entry order. Small batches bound pending
    # futures on Python versions lacking Executor.map(buffersize=...), so slow
    # network files cannot create an unbounded task queue or reorder results.
    chunk_size = max(1, args.header_workers * 4)
    with ThreadPoolExecutor(max_workers=args.header_workers) as pool:
        for begin in range(0, len(entries), chunk_size):
            chunk = entries[begin:begin+chunk_size]
            results = pool.map(headers, (entry["_path"] for entry in chunk))
            for entry, shapes in zip(chunk, results):
                dataset, split, hand = entry["dataset"], entry["split"], int(entry["handedness"])
                counts[dataset] += 1
                if hand not in (0, 1):
                    errors.append(f"{entry['_path']}: unknown handedness cannot safely decode MANO")
                frames = int(entry.get("frames", shapes.get("state", [0])[0]))
                if shapes.get("state") != [frames, 99]:
                    errors.append(f"{entry['_path']}: invalid 99D state header")
                if shapes.get("beta") not in ([10], [frames, 10]):
                    errors.append(f"{entry['_path']}: missing/invalid beta header {shapes.get('beta')}")
                if "beta_valid" in shapes and shapes["beta_valid"] not in ([], [frames]):
                    errors.append(f"{entry['_path']}: invalid beta_valid header")
                beta_storage[dataset][str(shapes.get("beta"))] += 1
                group = dataset, split, hand
                if len(selection[group]) < args.sample_sequences_per_group:
                    selection[group].append(entry)
                headers_checked += 1
                if headers_checked % 2000 == 0 or headers_checked == len(entries):
                    print(json.dumps({"phase": "headers", "checked": headers_checked,
                                      "total": len(entries), "last_dataset": dataset,
                                      "header_workers": args.header_workers,
                                      "elapsed_s": time.monotonic()-header_started}), flush=True)
    header_elapsed = time.monotonic()-header_started

    samples = []
    with torch.no_grad():
        for group, chosen in sorted(selection.items()):
            for entry in chosen:
                path, leaf = entry["_path"], entry["source_manifest"]
                if leaf not in applied_by_leaf or group[2] not in (0, 1):
                    continue
                shapes = headers(path)
                keys = [key for key in ("state", "beta", "beta_valid") if key in shapes]
                arrays = _load_arrays(path, keys)
                if "beta" not in arrays:
                    continue
                state, beta = arrays["state"], arrays["beta"]
                ids = np.unique(np.asarray([0, len(state)//2, len(state)-1], dtype=np.int64))
                selected_beta = np.broadcast_to(beta, (len(ids), 10)) if beta.ndim == 1 else beta[ids]
                known = arrays.get("beta_valid", np.asarray(True))
                valid = np.broadcast_to(known, len(ids)) if known.ndim == 0 else known[ids]
                if not np.isfinite(selected_beta).all() or not np.asarray(valid, dtype=bool).all():
                    errors.append(f"{path}: sampled beta is absent/nonfinite/invalid")
                    continue
                st = torch.tensor(np.array(state[ids]), device=args.device, dtype=torch.float32)
                bt = torch.tensor(np.array(selected_beta), device=args.device, dtype=torch.float32)
                is_right = torch.full((len(ids),), group[2] == 1, device=args.device)
                codec = codecs[applied_by_leaf[leaf]]
                geo = codec.geometry(st, bt, is_right)
                root_error = float((geo["joints"][:, 0] - st[:, :3]).abs().max())
                if root_error > 1e-6 or not torch.isfinite(geo["joints"]).all():
                    errors.append(f"{path}: geometry/root consistency failed")
                rest_state = st.clone()
                rest_state[:, :3] = 0
                rest_state[:, 3:] = torch.tensor([1, 0, 0, 0, 1, 0], device=args.device).repeat(16)
                rest = codec.geometry(rest_state, bt, is_right)["joints"]
                samples.append({"dataset": group[0], "split": group[1], "handedness": group[2],
                                "path": str(path), "sample_indices": ids.tolist(),
                                "beta_shape": list(beta.shape), "beta_abs_max": float(abs(selected_beta).max()),
                                "sampled_beta_axis_span_max": float(np.ptp(selected_beta, axis=0).max()),
                                "applied_left_fix": applied_by_leaf[leaf],
                                "state_J0_codec_max_abs_error_m": root_error,
                                "rest_extent_m": (rest.amax(1)-rest.amin(1)).cpu().tolist()})
    fix_by_dataset = {}
    for leaf in leaf_reports:
        dataset, fixed = leaf["dataset"], leaf["applied_left_fix"]
        if dataset in fix_by_dataset and fix_by_dataset[dataset] != fixed:
            errors.append(f"{dataset}: leaves disagree on actual left-shape convention")
        fix_by_dataset[dataset] = fixed
    dataset_names = sorted(counts)
    report = {"utc": datetime.now(timezone.utc).isoformat(),
              "script_sha256": script_sha256, "header_workers": args.header_workers,
              "total_sequences": len(entries), "headers_checked": headers_checked,
              "header_elapsed_s": header_elapsed,
              "audit_elapsed_s": time.monotonic()-audit_started,
              "phase": "failed" if errors else "complete", "manifest": str(args.manifest.resolve()),
              "manifest_sha256": sha256(args.manifest), "source_counts": dict(counts),
              "beta_storage_shapes": {name: dict(value) for name, value in beta_storage.items()},
              "live_asset_sha256": live_assets, "meta_conditional_fix_applied": meta_applied,
              "dataset_names": dataset_names,
              "actual_left_fix_by_dataset": fix_by_dataset,
              "actual_left_fix_by_dataset_id": [fix_by_dataset.get(name) for name in dataset_names],
              "per_sample_convention_flag": "actual_left_fix_by_dataset_id[dataset_id] AND handedness==0; right hand has no left flip",
              "leaf_contracts": leaf_reports, "sampled_sequences": samples, "errors": errors,
              "scope": "all storage headers; bounded stored beta/FK samples; not full data scan or physical accuracy",
              "conditioning_contract": "given current source beta10 + valid + actual left-shape convention; no beta output",
              "loss_contract": "current prediction and target decoded with same detached beta and source convention; future FK excluded",
              "missing_beta_policy": "unknown beta has valid=False; never silently claim zero beta is known; full joint-loss launch fails absent required source beta",
              "basis_conversion": "none; no claim source beta10 lies in an interchangeable cross-source shape basis"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + ".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(args.output)
    print(json.dumps({"phase": report["phase"], "output": str(args.output),
                      "sources": dict(counts), "sampled_sequences": len(samples), "errors": errors}), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
