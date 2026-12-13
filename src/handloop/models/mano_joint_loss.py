"""Fixed-shape current-pose supervision for pure-trajectory TWM training.

The network still predicts 99D. Given beta is detached, never predicted or
optimized. Predicted and reference rotations decode with the SAME beta and
source MANO convention; the reference decode is under no_grad. This measures
agreement with the supplied MANO fit, not independent landmark accuracy.

Only the 16 kinematic joints and five mesh vertices are skinned. Precomputed
linear rest-joint shape bases avoid constructing all 778 vertices at each step.
The result is numerically equivalent to full SMPL-X MANO LBS, checked by the
remote acceptance script. Existing position/rotation objectives stay external.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from handloop.geometry import state_to_rotmat
from handloop.visual.codec import MANO21_THUMB_FIRST_ORDER, MANOStateCodec


# These requests match the source preparation scripts, NOT the visual HaWoR
# renderer's unconditional left flip. Requested corrections are conditional on
# the actual licensed asset, exactly as MANOReferenceDecoder implements them.
SOURCE_LEFT_SHAPEDIRS_FIX = {
    "oakink2": False, "hot3d": True, "umetrack": True, "dexycb": False,
    "arctic": False, "interhand": True, "taco": False,
    "gigahands": False, "ho3d": False,
}
TIP_VERTICES = (744, 320, 443, 554, 671)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _ReducedMANO(nn.Module):
    """Exact MANO16 plus five selected LBS vertices, with frozen assets."""

    def __init__(self, layer: nn.Module, *, flip_left: bool = False):
        super().__init__()
        shape_dirs = layer.shapedirs[..., :10].detach().float().clone()
        if flip_left:
            shape_dirs[:, 0, :].mul_(-1)
        template = layer.v_template.detach().float()
        regressor = layer.J_regressor.detach().float()
        tips = torch.tensor(TIP_VERTICES, device=template.device)
        self.register_buffer("joint_template", regressor @ template)
        self.register_buffer("joint_shape_dirs", torch.einsum("jv,vck->jck", regressor, shape_dirs))
        self.register_buffer("tip_template", template[tips].clone())
        self.register_buffer("tip_shape_dirs", shape_dirs[tips].clone())
        posedirs = layer.posedirs.detach().float().reshape(135, 778, 3)
        self.register_buffer("tip_pose_dirs", posedirs[:, tips].reshape(135, 15).clone())
        self.register_buffer("tip_weights", layer.lbs_weights.detach().float()[tips].clone())
        self.register_buffer("parents", layer.parents.detach().clone())
        self.register_buffer("order", torch.tensor(MANO21_THUMB_FIRST_ORDER, dtype=torch.long))
        self.requires_grad_(False)

    def forward(self, rotations: Tensor, beta: Tensor) -> Tensor:
        from smplx.lbs import batch_rigid_transform
        joints = self.joint_template[None] + torch.einsum("nk,jck->njc", beta, self.joint_shape_dirs)
        posed_joints, transforms = batch_rigid_transform(rotations, joints, self.parents, dtype=torch.float32)
        identity = torch.eye(3, device=rotations.device, dtype=torch.float32)
        pose_feature = (rotations[:, 1:] - identity).reshape(-1, 135)
        tips = (self.tip_template[None]
                + torch.einsum("nk,vck->nvc", beta, self.tip_shape_dirs)
                + (pose_feature @ self.tip_pose_dirs).reshape(-1, 5, 3))
        tip_transform = torch.einsum("vj,njkl->nvkl", self.tip_weights, transforms)
        homogeneous = torch.cat((tips, torch.ones_like(tips[..., :1])), dim=-1)
        tips = (tip_transform @ homogeneous[..., None])[..., :3, 0]
        points = torch.cat((posed_joints, tips), dim=1)[:, self.order]
        # Remove shaped J0 before any state translation is introduced. This
        # loss has exactly zero dependence on predicted wrist translation.
        return points - points[:, :1]


class TWMManoJointLoss(nn.Module):
    """Root-relative current MANO geometry with fixed beta and explicit masks.

    ``dataset_names`` must have the SAME order as TrajectoryWindows.dataset_names.
    Unknown source names fail closed unless an audited explicit convention is
    supplied. Full MANO pose plus known shape/side is required: partial targets
    are skipped, not converted into invented complete MANO labels.

    All 21 landmarks are model-derived; unlike native Meta20 annotations the
    MANO thumb base is available from a complete fit. The zero-error wrist is
    excluded from the loss denominator, leaving 20 non-wrist points. An optional
    joint_valid mask further selects those derived points. No Procrustes fit,
    bone rescaling, root rotation removal, or robust clipping is performed.
    """

    def __init__(self, mano_models: str | Path, dataset_names: Sequence[str], *,
                 scale_m: float = 0.05,
                 source_left_shapedirs_fix: Mapping[str, bool] | None = None,
                 source_applied_left_shapedirs_fix: Mapping[str, bool] | None = None):
        super().__init__()
        if not math.isfinite(scale_m) or scale_m <= 0:
            raise ValueError("scale_m must be finite and positive")
        self.scale_m = float(scale_m)
        self.dataset_names = tuple(dataset_names)
        if not self.dataset_names or len(set(self.dataset_names)) != len(self.dataset_names):
            raise ValueError("dataset_names must be nonempty and unique")
        conventions = dict(SOURCE_LEFT_SHAPEDIRS_FIX)
        if source_left_shapedirs_fix is not None:
            if any(not isinstance(value, bool) for value in source_left_shapedirs_fix.values()):
                raise ValueError("source left shapedirs corrections must be explicit bool values")
            conventions.update(source_left_shapedirs_fix)
        missing = set(self.dataset_names) - conventions.keys()
        if missing:
            raise ValueError(f"Unaudited MANO source conventions: {sorted(missing)}")
        models = Path(mano_models)
        paths = {side: models / f"MANO_{side.upper()}.pkl" for side in ("left", "right")}
        codec = MANOStateCodec(paths["right"], paths["left"], left_shapedirs_fix=False)
        difference = (codec.layers["left"].shapedirs[:, 0, :]
                      - codec.layers["right"].shapedirs[:, 0, :]).abs().sum()
        self.conditional_fix_applied = bool(difference.item() < 1)
        self.source_fix_requested = {name: conventions[name] for name in self.dataset_names}
        applied = {name: conventions[name] and self.conditional_fix_applied for name in self.dataset_names}
        if source_applied_left_shapedirs_fix is not None:
            if (set(source_applied_left_shapedirs_fix) != set(self.dataset_names)
                    or any(not isinstance(value, bool) for value in source_applied_left_shapedirs_fix.values())):
                raise ValueError("Audited applied left-fix mapping must cover every dataset with bool values")
            applied = dict(source_applied_left_shapedirs_fix)
        self.source_fix_actual = applied
        self.register_buffer("source_fix_applied", torch.tensor(
            [applied[name] for name in self.dataset_names],
            dtype=torch.bool))
        self.decoders = nn.ModuleDict({
            "right": _ReducedMANO(codec.layers["right"]),
            "left_raw": _ReducedMANO(codec.layers["left"]),
            "left_fixed": _ReducedMANO(codec.layers["left"], flip_left=True),
        })
        self.asset_sha256 = {side: _sha256(path) for side, path in paths.items()}
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "TWMManoJointLoss":
        super().train(False)
        return self

    def beta_convention(self, dataset_id: Tensor, handedness: Tensor) -> Tensor:
        """Actual source asset flip for left hands; all right hands use flag0.

        This optional conditioning flag is derived from source metadata, not
        inferred from beta values. Unknown handedness has flag0 and must retain
        its separate unknown-side/shape-valid mask in the network.
        """
        if (dataset_id.shape != handedness.shape
                or dataset_id.dtype not in (torch.int32, torch.int64)
                or not bool(((dataset_id >= 0) & (dataset_id < len(self.dataset_names))).all())):
            raise ValueError("Invalid shape/source IDs for beta convention")
        return self.source_fix_applied[dataset_id.long()] & (handedness == 0)

    def joints21(self, state: Tensor, beta: Tensor, handedness: Tensor,
                 dataset_id: Tensor) -> Tensor:
        """Decode valid finite flat batches into wrist-relative [N,21,3].

        This helper also detaches beta. The reference caller remains responsible
        for no_grad; forward applies it to reference automatically.
        """
        n = len(state)
        if (state.shape != (n, 99) or beta.shape != (n, 10)
                or handedness.shape != (n,) or dataset_id.shape != (n,)):
            raise ValueError("joints21 requires [N,99]/[N,10]/[N]/[N]")
        if not bool(((handedness == 0) | (handedness == 1)).all()):
            raise ValueError("joints21 requires known 0=left or 1=right")
        if (dataset_id.dtype not in (torch.int32, torch.int64)
                or not bool(((dataset_id >= 0) & (dataset_id < len(self.dataset_names))).all())):
            raise ValueError("Invalid source dataset_id")
        with torch.autocast(device_type=state.device.type, enabled=False):
            rotations = state_to_rotmat(state.float())
            fixed_beta = beta.detach().float()
            result = state.new_zeros((n, 21, 3), dtype=torch.float32)
            fixed = self.beta_convention(dataset_id, handedness)
            selections = {"right": handedness == 1,
                          "left_raw": (handedness == 0) & ~fixed,
                          "left_fixed": (handedness == 0) & fixed}
            for name, selected in selections.items():
                if bool(selected.any()):
                    result[selected] = self.decoders[name](rotations[selected], fixed_beta[selected])
            return result

    def forward(self, prediction: Tensor, target: Tensor, beta: Tensor,
                handedness: Tensor, dataset_id: Tensor, *, beta_valid: Tensor,
                gt_mask: Tensor, sample_valid: Tensor | None = None,
                joint_valid: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Return local mean distance/scale and detached exact diagnostics.

        For DDP with unequal valid counts, aggregate point_count and reweight
        this local mean before DDP's gradient average. An empty rank returns a
        differentiable zero without touching masked NaNs. Distances in metres
        and mm are unweighted; caller applies the chosen auxiliary coefficient.
        """
        n = len(prediction)
        device = prediction.device
        if (prediction.shape != (n, 99) or target.shape != prediction.shape
                or beta.shape != (n, 10) or handedness.shape != (n,)
                or dataset_id.shape != (n,) or beta_valid.shape != (n,)
                or gt_mask.shape != (n, 17)):
            raise ValueError("Current MANO joint loss batch shapes disagree")
        selected = beta_valid.bool() & gt_mask.bool().all(-1)
        selected &= (handedness == 0) | (handedness == 1)
        if sample_valid is not None:
            if sample_valid.shape != (n,):
                raise ValueError("sample_valid must have shape [N]")
            selected &= sample_valid.bool()
        if joint_valid is None:
            joint_valid = torch.ones(n, 21, dtype=torch.bool, device=device)
        elif joint_valid.shape != (n, 21):
            raise ValueError("joint_valid must have shape [N,21]")
        joint_valid = joint_valid.bool().clone()
        joint_valid[:, 0] = False
        selected &= joint_valid.any(-1)
        # Select before rotations/FK so unavailable NaN labels cannot enter
        # autograd, and raise on bad available labels instead of hiding them.
        pred, ref, fixed_beta = prediction[selected], target[selected].detach(), beta[selected].detach()
        for value, name in ((pred, "prediction"), (ref, "target"), (fixed_beta, "beta")):
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"Nonfinite available current joint-loss {name}")
        count = joint_valid[selected].sum().detach()
        empty = prediction.reshape(-1)[:0].float().sum()
        if bool(selected.any()):
            predicted = self.joints21(pred, fixed_beta, handedness[selected], dataset_id[selected])
            with torch.no_grad():
                reference = self.joints21(ref, fixed_beta, handedness[selected], dataset_id[selected])
            distances = torch.linalg.vector_norm(predicted-reference, dim=-1)[joint_valid[selected]]
            point_distances = torch.linalg.vector_norm(predicted-reference, dim=-1)
            tip_slots = torch.tensor([4, 8, 12, 16, 20], device=device)
            tips_valid = joint_valid[selected][:, tip_slots]
            tip_total = point_distances[:, tip_slots][tips_valid].sum()
            tip_count = tips_valid.sum().detach()
            total_m = distances.sum()
            mean_m = total_m / count.clamp_min(1)
            max_m = distances.detach().max()
        else:
            total_m = mean_m = empty
            max_m = torch.zeros((), device=device)
            tip_total = empty
            tip_count = torch.zeros((), device=device, dtype=torch.long)
        return mean_m / self.scale_m, {
            "mean_mm": mean_m.detach() * 1000,
            "max_mm": max_m * 1000,
            "distance_sum_m": total_m.detach(),
            "point_count": count,
            "sample_count": selected.sum().detach(),
            "tip_mean_mm": (tip_total / tip_count.clamp_min(1)).detach() * 1000,
            "tip_distance_sum_m": tip_total.detach(),
            "tip_point_count": tip_count,
        }

    def provenance(self) -> dict[str, Any]:
        return {"objective": "current wrist-relative MANO fit geometry; beta is fixed condition",
                "prediction": "99D only; no beta output or beta target regression",
                "reference": "same given detached beta and source decoder as prediction; no_grad",
                "points": "MANO16 + five mesh vertices; thumb-first; wrist excluded from average",
                "tip_vertices": list(TIP_VERTICES), "point_order": list(MANO21_THUMB_FIRST_ORDER),
                "units": "metres; mean Euclidean error / scale_m",
                "scale_m": self.scale_m, "dataset_names": list(self.dataset_names),
                "source_left_shapedirs_fix_requested": self.source_fix_requested,
                "source_left_shapedirs_fix_applied": self.source_fix_actual,
                "conditional_fix_applied_to_requested_sources": self.conditional_fix_applied,
                "asset_sha256": self.asset_sha256,
                "implementation": "linear rest-joint shape basis; exact selected-vertex MANO LBS FP32"}
