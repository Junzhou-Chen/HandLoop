"""Fixed RGB validation coverage without changing training or test protocols.

Selection uses source/recording/hand metadata only, never predictions or label
errors. The audit describes the existing RGB validation pool; it does not claim
that these recordings were unseen by motion pretraining.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import json


def _source(manifest, record):
    source = record.get('dataset', manifest.get('dataset'))
    if not isinstance(source, str) or not source:
        raise ValueError('RGB validation source identity must be explicit')
    return source


def _physical(record):
    # Prefer explicit physical/split identities over a hand/view-specific name.
    for field in ('physical_recording', 'split_group', 'parent_recording', 'recording'):
        value = record.get(field)
        if isinstance(value, str) and value:
            return value
    raise ValueError('RGB validation recording identity must be explicit')


def _spread_order(values):
    """Visit endpoints and progressively bisect a metadata-ordered sequence."""
    values = list(values)
    if len(values) < 3:
        return deque(values)
    result = [values[0], values[-1]]
    pending = deque([(1, len(values)-2)])
    while pending:
        first, last = pending.popleft()
        if first > last:
            continue
        middle = (first + last) // 2
        result.append(values[middle])
        pending.append((first, middle-1))
        pending.append((middle+1, last))
    return deque(result)


def build_rgb_validation_selection(dataset, windows_per_source, *, required_sources=None):
    """Return fixed window indices and a JSON-serializable provenance audit.

    The positive budget applies independently to each source. Within a source,
    cycle physical recordings first and alternate their available hands. Short
    sources are included completely; long sources cannot crowd them out. The
    handedness convention is 0=left, 1=right, matching the RGB loader. Only
    existing ``val`` records are accepted, and declared physical identities must
    not span train/val. Cross-stage exposure needs a separate motion audit.
    """
    if type(windows_per_source) is not int or windows_per_source < 1:
        raise ValueError('RGB validation windows_per_source must be a positive integer')
    manifest = dataset.manifest
    split_by_identity = {}
    for record in manifest.get('records', []):
        split = record.get('split')
        if split not in ('train', 'val'):
            raise ValueError('RGB validation selection excludes held-out test')
        identity = (_source(manifest, record), _physical(record))
        previous = split_by_identity.setdefault(identity, split)
        if previous != split:
            raise ValueError('RGB physical recording overlaps train and validation: ' + str(identity))
    metadata = {}
    for record_index, record in enumerate(dataset.records):
        if record.get('split') != 'val':
            raise ValueError('RGB validation selection requires a validation dataset')
        hand = record.get('handedness')
        if hand is None:
            # Legacy Dex metadata can omit this field. The loader has already
            # validated that the reference has exactly one constant hand.
            hand = int(dataset._load_reference(record_index)['handedness'][0])
        if type(hand) is not int or hand not in (0, 1):
            raise ValueError('RGB validation needs explicit 0/1 hand identity')
        metadata[record_index] = (_source(manifest, record), _physical(record), hand)
    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for index, (record_index, start, count) in enumerate(dataset.windows):
        source, parent, hand = metadata[record_index]
        pools[source][parent][hand].append(index)
    if not pools:
        raise ValueError('No RGB validation windows')
    if required_sources is not None and set(pools) != set(required_sources):
        raise ValueError('RGB validation sources do not match required sources: ' +
                         str({'actual': sorted(pools), 'required': sorted(required_sources)}))
    selected = []
    for source in sorted(pools):
        groups = {}
        hands = {}
        cursors = {}
        for parent_number, (parent, by_hand) in enumerate(sorted(pools[source].items())):
            groups[parent] = {}
            hands[parent] = sorted(by_hand)
            # Alternate the first hand across parents too: a budget smaller
            # than the number of bimanual recordings must not pick left only.
            cursors[parent] = parent_number % len(hands[parent])
            for hand, indices in by_hand.items():
                ordered = sorted(indices, key=lambda index: (
                    dataset.records[dataset.windows[index][0]]['recording'],
                    dataset.windows[index][1], index))
                groups[parent][hand] = _spread_order(ordered)
        available = sum(len(indices) for by_hand in pools[source].values() for indices in by_hand.values())
        target = min(windows_per_source, available)
        source_selected = []
        while len(source_selected) < target:
            advanced = False
            for parent in groups:
                order = hands[parent]
                for offset in range(len(order)):
                    position = (cursors[parent] + offset) % len(order)
                    queue = groups[parent][order[position]]
                    if queue:
                        source_selected.append(queue.popleft())
                        cursors[parent] = (position+1) % len(order)
                        advanced = True
                        break
                if len(source_selected) == target:
                    break
            if not advanced:
                raise RuntimeError('RGB validation selector exhausted before its declared budget')
        selected.extend(source_selected)
    indices = sorted(selected)
    rows = []
    for index in indices:
        record_index, start, count = dataset.windows[index]
        source, parent, hand = metadata[record_index]
        rows.append({'window_index': index, 'source': source, 'physical_recording': parent,
                     'recording': dataset.records[record_index]['recording'],
                     'handedness': hand, 'start': int(start), 'frames': int(count)})
    encoded = json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    by_source = {}
    for source in sorted(pools):
        subset = [row for row in rows if row['source'] == source]
        all_indices = [index for by_hand in pools[source].values() for group in by_hand.values() for index in group]
        by_source[source] = {
            'available_windows': len(all_indices), 'selected_windows': len(subset),
            'selected_frames': sum(row['frames'] for row in subset),
            'available_physical_recordings': len(pools[source]),
            'selected_physical_recordings': len({row['physical_recording'] for row in subset}),
            'hand_windows': dict(Counter('left' if row['handedness'] == 0 else 'right' for row in subset)),
            'hand_frames': {name: sum(row['frames'] for row in subset if row['handedness'] == hand)
                            for hand, name in ((0, 'left'), (1, 'right'))},
        }
    return indices, {
        'schema': 'handloop.rgb_validation_selection.v1',
        'policy': 'source budget; round-robin physical recording and available hand; temporal spread',
        'split': 'val', 'windows_per_source': windows_per_source,
        'source_manifest_sha256': dataset.manifest_sha256,
        'selection_sha256': hashlib.sha256(encoded).hexdigest(),
        'selected_windows': len(rows), 'selected_frames': sum(row['frames'] for row in rows),
        'by_source': by_source, 'windows': rows,
        'exposure_note': 'existing RGB val; unseen by motion pretraining is not asserted',
    }
