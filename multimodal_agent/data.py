"""Paired ingestion, leakage-aware splitting, and train-fitted transforms."""
import hashlib, json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageOps
from scipy import sparse
from sklearn.model_selection import GroupShuffleSplit


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def load_manifest(path, seed=42):
    path = Path(path).resolve(); cfg = json.loads(path.read_text())
    from .planning import infer_task
    if not cfg.get('objective'): raise ValueError('A user objective is required')
    cfg.setdefault('task',infer_task(cfg['objective']))
    if cfg.get('task') not in {'retrieval','clustering','classification','prediction'}:
        raise ValueError('task must be retrieval, clustering, classification, or prediction')
    if len(cfg.get('modalities', [])) != 2: raise ValueError('Exactly two paired modalities required')
    raw, ids, provenance, dedup_keys = [], None, [], []
    for spec in cfg['modalities']:
        source = (path.parent/spec['path']).resolve(); kind = spec['kind']
        provenance.append({'path':str(source), 'sha256':sha256(source), 'kind':kind})
        if kind in {'image','text'}:
            rows = json.loads(source.read_text()); row_ids = np.array([str(r['id']) for r in rows])
            if kind == 'text':
                value = [str(r[spec.get('field','text')]) for r in rows]
                # Exact repeated captions must stay in one split.
                dedup_keys.append(value)
            else:
                value, keys = [], []
                for r in rows:
                    image_path = source.parent/r[spec.get('field','image')]
                    digest = sha256(image_path)
                    if r.get('sha256') and digest != r['sha256']: raise ValueError('Image checksum mismatch')
                    with Image.open(image_path) as img:
                        img = ImageOps.exif_transpose(img).convert('L').resize((32,32))
                        pixels = np.asarray(img, dtype=np.float32)/255
                    value.append(pixels.ravel()); keys.append(hashlib.sha256(pixels.tobytes()).hexdigest())
                value = np.stack(value); dedup_keys.append(keys)
                provenance[-1]['image_content_digest'] = hashlib.sha256(''.join(keys).encode()).hexdigest()
        elif kind in {'rna','atac'} and source.suffix == '.h5':
            with h5py.File(source) as h:
                g = h['matrix']; shape = tuple(g['shape'][:])
                matrix = sparse.csc_matrix((g['data'][:],g['indices'][:],g['indptr'][:]),shape=shape)
                types = g['features/feature_type'][:].astype(str)
                value = matrix[types == spec['feature_type']].T.tocsr().astype(np.float32)
                row_ids = g['barcodes'][:].astype(str)
        elif kind in {'rna','atac','tabular'}:
            with np.load(source, allow_pickle=False) as f:
                value = f[spec.get('key','X')].astype(np.float32); row_ids = f['ids'].astype(str)
        else: raise ValueError(f'Unsupported modality: {kind}')
        if ids is None: ids = row_ids
        if not np.array_equal(ids, row_ids): raise ValueError('Paired IDs must match in the same order')
        if len(set(row_ids)) != len(row_ids): raise ValueError('Duplicate sample IDs')
        if not isinstance(value, list):
            if value.ndim != 2 or value.shape[1] == 0: raise ValueError('Empty or invalid feature matrix')
            data = value.data if sparse.issparse(value) else value
            if not np.isfinite(data).all(): raise ValueError('Nonfinite data; resolve missingness explicitly')
            if kind in {'rna','atac'} and (data < 0).any(): raise ValueError('Counts must be nonnegative')
        raw.append(value)
    n = len(ids)
    if n < 40: raise ValueError('At least 40 paired samples required')
    labels = groups = None
    if cfg.get('metadata'):
        meta = json.loads((path.parent/cfg['metadata']).read_text())
        if [str(r['id']) for r in meta] != ids.tolist(): raise ValueError('Metadata IDs do not match')
        if cfg['task'] == 'classification': labels = np.array([str(r['label']) for r in meta])
        groups = [str(r.get('group',r['id'])) for r in meta]
    if cfg['task'] == 'classification' and labels is None: raise ValueError('Classification requires metadata labels')
    # Union repeated content and supplied patient/study groups, including transitive matches.
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for keys in dedup_keys + ([groups] if groups is not None else []):
        seen = {}
        for i,k in enumerate(keys):
            if k in seen: parent[find(i)] = find(seen[k])
            else: seen[k] = i
    group_ids = np.array([find(i) for i in range(n)])
    selected = np.sort(np.random.default_rng(seed).choice(n,min(n,cfg.get('sample_limit',n)),replace=False))
    cfg['total_source_samples'] = n; cfg['used_samples'] = len(selected)
    raw = [[v[i] for i in selected] if isinstance(v,list) else v[selected] for v in raw]
    if labels is not None: labels = labels[selected]
    return cfg, raw, ids[selected], labels, group_ids[selected], provenance


def split_indices(groups, seed):
    idx = np.arange(len(groups))
    trainval,test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(idx,groups=groups))
    tr,va = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+1).split(trainval,groups=groups[trainval]))
    result = {'train':trainval[tr], 'validation':trainval[va], 'test':test}
    if min(map(len,result.values())) < 8: raise ValueError('Too few independent samples/groups for split')
    return result



class InputError(ValueError):
    """Invalid scientific input or unsupported execution contract (Project 2 convention)."""
