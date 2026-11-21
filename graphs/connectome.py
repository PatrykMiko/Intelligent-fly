"""Import pełnego zbioru sklasyfikowanych neuronów MaleCNS v1.0.

Bez wyboru regionu, progu liczby synaps ani usuwania izolowanych neuronów.
Polaryzacja to jawne uproszczenie modelowe, nie pomiar siły synaps.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from graphs.spec import GraphSpec

VERSION = 1
SOURCE_PAGE = 'https://male-cns.janelia.org/download/'
BASE_URL = 'https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/'
FILES = {
    'annotations': 'body-annotations-male-cns-v1.0-minconf-0.5.feather',
    'neurotransmitters': 'body-neurotransmitters-male-cns-v1.0.feather',
    'weights': 'connectome-weights-male-cns-v1.0-minconf-0.5.feather',
}
# Fixed neuronal sign convention; ambiguous/modulatory NTs retain edges with a
# provisional +1, explicitly counted below. No claim of biological polarity.
NT_SIGNS = {'acetylcholine': 1, 'gaba': -1, 'glutamate': -1, 'histamine': -1}
LEG_ORDER = [('fl', 'L'), ('fl', 'R'), ('ml', 'L'), ('ml', 'R'), ('hl', 'L'), ('hl', 'R')]
POLICY = {
    'version': VERSION, 'release': 'MaleCNS v1.0', 'license': 'CC-BY-4.0',
    'source_page': SOURCE_PAGE, 'neurons': 'all annotation rows with nonempty superclass; retain isolated',
    'connections': 'all positive connections with both endpoints in neuron set; no count threshold',
    'self_loops': 'retain', 'duplicates': 'sum counts', 'normalization': 'incoming absolute sum = 1',
    'signs': NT_SIGNS, 'ambiguous_or_modulatory_sign': 1,
    'sign_note': 'provisional model assumption; NOT receptor-specific biological polarity',
    'screen': 'superclass=ol_sensory AND class=visual',
    'state': 'superclass=vnc_sensory AND class=mechanosensory_proprioceptive AND entryNerve in ProLN,MesoLN,MetaLN',
    'output': 'superclass=vnc_motor AND subclass fl/ml/hl AND somaSide L/R',
    'bit_order': [f'{leg}_{side}' for leg, side in LEG_ORDER],
    'interface_note': 'learned artificial screen/state encoding and scalar bit readout; not muscle simulation',
}


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def annotation_roles(rows):
    selected = sorted((r for r in rows if r.get('superclass')), key=lambda r: r['bodyId'])
    ids = np.array([r['bodyId'] for r in selected], dtype=np.int64)
    if not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError('Empty or duplicate classified body IDs')
    screen = [i for i, r in enumerate(selected) if r['superclass'] == 'ol_sensory' and r.get('class') == 'visual']
    sensors = [i for i, r in enumerate(selected) if r['superclass'] == 'vnc_sensory'
               and r.get('class') == 'mechanosensory_proprioceptive'
               and r.get('entryNerve') in ('ProLN', 'MesoLN', 'MetaLN')]
    motors = [np.array([i for i, r in enumerate(selected) if r['superclass'] == 'vnc_motor'
                       and (r.get('subclass'), r.get('somaSide')) == pair], dtype=np.int64) for pair in LEG_ORDER]
    if not screen or not sensors or any(not len(m) for m in motors):
        raise ValueError('Missing annotated input/state/leg output group; refusing arbitrary fallback')
    return ids, np.array(screen, dtype=np.int64), np.array(sensors, dtype=np.int64), motors


def map_edges(ids, pre, post, weights):
    pre, post, weights = np.asarray(pre), np.asarray(post), np.asarray(weights)
    if pre.dtype.kind not in 'iu' or post.dtype.kind not in 'iu':
        raise ValueError('Edge endpoints must be integer body IDs')
    if not np.isfinite(weights).all() or (weights <= 0).any() or (weights != np.floor(weights)).any():
        raise ValueError('Synapse counts must be positive finite integers')
    src, dst = np.searchsorted(ids, pre), np.searchsorted(ids, post)
    keep = (src < len(ids)) & (dst < len(ids))
    keep &= (ids[np.minimum(src, len(ids)-1)] == pre) & (ids[np.minimum(dst, len(ids)-1)] == post)
    return src[keep].astype(np.int32), dst[keep].astype(np.int32), weights[keep].astype(np.float32)


def coalesce_counts(src, dst, counts, n):
    keys = src.astype(np.int64) * n + dst
    order = np.argsort(keys, kind='stable')
    keys = keys[order]
    values = counts[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    values = np.add.reduceat(values.astype(np.float64), starts).astype(np.float32)
    keys = keys[starts]
    return (keys // n).astype(np.int32), (keys % n).astype(np.int32), values


def import_graph(raw, progress=print):
    try:
        import pyarrow as pa
        import pyarrow.feather as feather
    except ImportError as exc:
        raise RuntimeError('Install requirements-connectome.txt (pyarrow)') from exc
    raw = Path(raw)
    sources = {key: {'filename': name, 'url': BASE_URL + name, 'sha256': file_sha256(raw / name)}
               for key, name in FILES.items()}
    annotations = feather.read_table(raw / FILES['annotations']).to_pylist()
    ids, inputs, sensors, motors = annotation_roles(annotations)
    summary = {'annotation_rows': len(annotations), 'classified_neurons': len(ids),
               'excluded_unclassified_annotation_rows': len(annotations)-len(ids)}
    del annotations
    nts = feather.read_table(raw / FILES['neurotransmitters'], columns=['body', 'consensus_nt'])
    selected_ids = set(ids.tolist())
    labels = {}
    for batch in nts.to_batches():
        for row in batch.to_pylist():
            if row['body'] in selected_ids:
                if row['body'] in labels:
                    raise ValueError('Duplicate neurotransmitter body ID')
                labels[row['body']] = row['consensus_nt']
    del nts, selected_ids
    nt_labels = [labels.get(int(i)) or 'missing' for i in ids]
    neuron_sign = np.array([NT_SIGNS.get(label, 1) for label in nt_labels], dtype=np.float32)
    uncertain = np.array([label not in NT_SIGNS for label in nt_labels])
    summary.update(nt_counts=dict(Counter(nt_labels)), provisional_sign_neurons=int(uncertain.sum()))
    del labels, nt_labels
    parts = []
    raw_count = raw_synapses = kept_synapses = 0
    with pa.memory_map(str(raw / FILES['weights']), 'r') as stream:
        reader = pa.ipc.open_file(stream)
        columns = ['body_pre', 'body_post', 'weight']
        if not set(columns) <= set(reader.schema.names):
            raise ValueError(f'Unsupported weights schema: {reader.schema.names}')
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            pre, post, weight = [batch.column(batch.schema.get_field_index(c)).to_numpy(zero_copy_only=False) for c in columns]
            s, d, w = map_edges(ids, pre, post, weight)
            if len(s): parts.append((s, d, w))
            raw_count += len(pre); raw_synapses += int(weight.sum()); kept_synapses += int(w.astype(np.float64).sum())
            if i % 100 == 0: progress(f'Import: {i+1}/{reader.num_record_batches} porcji', flush=True)
    if not parts: raise ValueError('No edges between classified neurons')
    src, dst, counts = [np.concatenate([part[j] for part in parts]) for j in range(3)]
    del parts
    retained_rows = len(src)
    src, dst, counts = coalesce_counts(src, dst, counts, len(ids))
    summary.update(raw_connection_rows=raw_count, raw_synapses=raw_synapses, retained_connection_rows=retained_rows,
                   excluded_connection_rows=raw_count-retained_rows, retained_synapses=kept_synapses,
                   excluded_synapses=raw_synapses-kept_synapses, merged_duplicate_rows=retained_rows-len(src),
                   self_loops=int((src == dst).sum()), provisional_sign_edges=int(uncertain[src].sum()),
                   input_neurons=len(inputs), state_neurons=len(sensors), output_neurons=[len(m) for m in motors])
    g = GraphSpec(len(ids), src, dst, neuron_sign[src], counts, inputs, sensors, motors,
                  {'kind': 'malecns', 'policy': POLICY, 'sources': sources, 'import_summary': summary})
    return g.normalize().validate(), ids
