"""One-command staged workflow; ledger/failure conventions adapted from Project 2."""
import importlib.metadata, json, pickle, platform, time, shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from .data import load_manifest,split_indices
from .preprocessing import Preprocessor
from .profile import profile_dataset, render_summary
from .planning import make_plan
from .execution import run_candidates
from .trainer import encode
from .evaluation_metrics import retrieval
from .evaluation import downstream
from .reporting import generate_report,plot_embedding

def dump(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False))

def _run(manifest,output,seed,epochs,backend,planner,checkpoint):
    start=time.time(); out=Path(output).resolve()
    out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(2)
    checkpoint('inspection')
    cfg,raw,ids,labels,groups,provenance=load_manifest(manifest,seed)
    splits=split_indices(groups,seed); tr,va,te=[splits[k] for k in ['train','validation','test']]
    if labels is not None:
        le=LabelEncoder().fit(labels[tr]); labels=le.transform(labels)
        if len(np.unique(labels[tr]))<2: raise ValueError('Training split needs at least two classes')
    inspection=out/'inspection'; inspection.mkdir()
    profile=profile_dataset(cfg,raw,labels,tr)
    dump(inspection/'profile.json',profile)
    (inspection/'profile.md').write_text(render_summary(profile),encoding='utf-8')
    checkpoint('planning',objective=cfg['objective'],task=cfg['task'])
    plan=make_plan(profile,out/'planning',backend=backend,max_epochs=epochs,planner=planner)
    dump(out/'plan.json',plan); dump(out/'dataset_manifest.json',cfg)
    checkpoint('preprocessing')
    processors=[];xs=[];preprocessing=[]
    for spec,x in zip(cfg['modalities'],raw):
        get=lambda idx:[x[i] for i in idx] if isinstance(x,list) else x[idx]
        pp=Preprocessor(spec['kind'],seed); train=pp.fit_transform(get(tr))
        transformed=np.zeros((len(ids),train.shape[1]),dtype=np.float32);transformed[tr]=train
        transformed[va]=pp.transform(get(va));transformed[te]=pp.transform(get(te))
        processors.append(pp);xs.append(transformed);preprocessing.append({'modality':spec['name'],'steps':pp.describe()})
    with (out/'preprocessors.pkl').open('wb') as f: pickle.dump(processors,f)
    dump(out/'preprocessing.json',preprocessing)
    checkpoint('execution')
    winner,winner_score,chosen,candidates=run_candidates(
        plan,[x[tr] for x in xs],[x[va] for x in xs],seed=seed,
        train_y=None if labels is None else labels[tr],
        validation_y=None if labels is None else labels[va],out=out/'execution')
    dump(out/'experiments.json',candidates)
    checkpoint('evaluation',test_accessed=True,selected_method=chosen)
    # This is the first evaluation of the selected model on the untouched test split.
    z=encode(winner,xs); joint,clusters,analysis=downstream(z,tr,va,te,xs,labels,seed)
    test_ret=retrieval(z[0][te],z[1][te])
    # Non-training and shuffled-pair controls, evaluated after selection only.
    torch.manual_seed(seed+900); random_model=type(winner)([x.shape[1] for x in xs],0 if labels is None else len(np.unique(labels)))
    random_z=encode(random_model,[x[te] for x in xs])
    shuffled=np.random.default_rng(seed+11).permutation(len(te))
    controls={'untrained_encoder_retrieval':retrieval(*random_z), 'shuffled_pair_retrieval':retrieval(z[0][te],z[1][te][shuffled])}
    results={'dataset':cfg['name'],'objective':cfg['objective'],'seed':seed,'selected_method':chosen,
        'validation_selection_score':winner_score,'selection_metric':plan['selection_metric'],'planner_backend':plan['planner_backend'],
        'samples':{'source':cfg['total_source_samples'],'used':len(ids),**{k:len(v) for k,v in splits.items()}},
        'retrieval':test_ret,'downstream':analysis,'controls':controls,'elapsed_seconds':time.time()-start,
        'limitations':['Single split and seed; small CPU subsets, not full-dataset benchmark results.',
                      'Raw-pixel/SVD image features lack pretrained biomedical semantics.',
                      'PBMC subset is a single donor; no cell-type labels or external biological validation.',
                      'ROCO exact duplicates grouped, but article/patient identifiers are unavailable; related-study leakage remains possible.',
                      'Prediction scores measure standardized reduced features, not raw gene counts or clinical accuracy.',
                      'Only paired complete observations and two modalities are supported; missing views are rejected.']}
    split_labels=np.empty(len(ids),dtype='<U10')
    for key,idx in splits.items():split_labels[idx]=key
    np.savez_compressed(out/'representations.npz',ids=ids,split=split_labels,modality_a=z[0],modality_b=z[1],joint=joint,clusters=clusters)
    np.savez_compressed(out/'transformed_features.npz',a=xs[0],b=xs[1])
    from .exports import export_tables
    export_tables(out)
    torch.save({'state_dict':winner.state_dict(),'input_dims':[x.shape[1] for x in xs],'latent_dim':24,
                'classes':0 if labels is None else len(np.unique(labels)),'method':chosen},out/'model.pt')
    dump(out/'splits.json',{k:ids[v].tolist() for k,v in splits.items()})
    dump(out/'provenance.json',{'inputs':provenance,'python':platform.python_version(),'platform':platform.platform(),
         'versions':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','torch','pillow','h5py']}})
    dump(out/'results.json',results)
    evaluation=out/'evaluation'; evaluation.mkdir()
    for name in ['results.json','clustering.csv','retrieval.csv']:
        shutil.copy2(out/name,evaluation/name)
    for name in ['model.pt','representations.npz','transformed_features.npz','preprocessors.pkl','preprocessing.json']:
        shutil.copy2(out/name,out/'execution'/name)
    shutil.copy2(out/'splits.json',inspection/'splits.json')
    shutil.copy2(out/'provenance.json',inspection/'provenance.json')
    checkpoint('reporting')
    plot_embedding(joint,clusters,split_labels,out/'embedding.png')
    generate_report(out,cfg,plan,results,candidates,preprocessing)
    print(f'Completed {chosen}; test R@1={test_ret["mean_recall_at_1"]:.4f}; saved {out}',flush=True)
    return results


def run(manifest, output, seed=42, epochs=35, *, backend='policy', planner=None):
    """Protect prior attempts and persist stage status, including machine-readable failures."""
    out = Path(output).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f'Output must be new or empty: {out}')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Seed must be an integer in 0..2**32-1')
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError('Epoch ceiling must be 1..1000')
    if backend not in {'policy','codex'}:
        raise ValueError('Planner must be policy or codex')
    out.mkdir(parents=True, exist_ok=True)
    state = {'schema_version': '1.0', 'status': 'running', 'stage': 'starting',
             'dataset_manifest': str(Path(manifest).resolve()), 'planner_backend': backend,
             'seed': seed, 'max_epochs': epochs, 'test_accessed': False, 'events': [],
             'artifacts': {'profile': 'inspection/profile.json', 'plan': 'planning/modeling_plan.json',
                           'execution': 'execution/execution_report.json', 'evaluation': 'evaluation/results.json',
                           'representations': 'execution/representations.npz', 'report': 'generated_report.md'}}
    def checkpoint(stage, **updates):
        state.update(stage=stage, **updates)
        state['events'].append({'stage': stage, 'timestamp_utc': datetime.now(timezone.utc).isoformat()})
        dump(out/'pipeline.json', state)
    checkpoint('starting')
    try:
        result = _run(manifest, out, seed, epochs, backend, planner, checkpoint)
    except (Exception, KeyboardInterrupt) as exc:
        failure = {'status': 'failed', 'stage': state['stage'],
                   'error_type': type(exc).__name__, 'message': str(exc)}
        dump(out/'validation_error.json', failure)
        checkpoint(state['stage'], status='failed', error=failure)
        raise
    checkpoint('completed', status='completed')
    return result


def main(argv=None):
    from .cli import run_main
    return run_main(argv)

if __name__ == '__main__':
    raise SystemExit(main())
