"""Train planned candidates, review validation evidence once, then evaluate the winner."""
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import pickle
import platform
import shutil
import time

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from .contracts import save
from .data import load_manifest,split_indices
from .profile import profile_dataset,render_summary
from .planning import make_plan, review_validation
from .preprocessing import Preprocessor
from .execution import run_planned_candidates
from .trainer import encode_batched
from .models import PlannedDualEncoder
from .evaluation_metrics import retrieval
from .evaluation import downstream
from .reporting import generate_report,plot_embedding


def subset(values,indices):
    return [values[i] for i in indices] if isinstance(values,list) else values[indices]


def assemble(train,validation,test,splits,n):
    result=np.empty((n,train.shape[1]),dtype=np.float32)
    for key,values in [('train',train),('validation',validation),('test',test)]:result[splits[key]]=values
    return result


def _run(manifest,out,seed,epochs,planner,checkpoint):
    start=time.monotonic();torch.set_num_threads(2)
    checkpoint('inspection')
    cfg,raw,ids,labels,groups,provenance=load_manifest(manifest,seed)
    splits=split_indices(groups,seed);tr,va,te=[splits[k] for k in ['train','validation','test']]
    encoder=None;train_y=validation_y=None
    if labels is not None:
        encoder=LabelEncoder().fit(labels[tr])
        if len(encoder.classes_)<2:raise ValueError('Training split needs at least two classes')
        train_y=encoder.transform(labels[tr]);validation_y=encoder.transform(labels[va])
    profile=profile_dataset(cfg,raw,labels,tr)
    inspection=out/'inspection';inspection.mkdir()
    save(inspection/'profile.json',profile)
    (inspection/'profile.md').write_text(render_summary(profile),encoding='utf-8')
    save(out/'dataset_manifest.json',cfg)
    save(out/'splits.json',{k:ids[v].tolist() for k,v in splits.items()})
    checkpoint('planning',objective=cfg['objective'],task=cfg['task'])
    plan=make_plan(profile,out/'planning',backend='codex',max_epochs=epochs,planner=planner)
    save(out/'plan.json',plan)
    checkpoint('reference_preprocessing',planner_backend=plan['planner_backend'])
    train_raw=[subset(v,tr) for v in raw];validation_raw=[subset(v,va) for v in raw]
    # Same train-fitted reference targets for every candidate, independent of AI preprocessing choices.
    reference_processors=[];reference_train=[];reference_validation=[]
    for view,a,b in zip(cfg['modalities'],train_raw,validation_raw):
        processor=Preprocessor(view['kind'],seed)
        reference_train.append(processor.fit_transform(a));reference_validation.append(processor.transform(b))
        reference_processors.append(processor)
    with (out/'reference_preprocessors.pkl').open('wb') as f:pickle.dump(reference_processors,f)
    save(out/'reference_preprocessing.json',{'version':'fixed_reference_v1','fit_on':'train',
         'used_for':'Common cross-modal prediction targets, not candidate model inputs',
         'modalities':[p.describe() for p in reference_processors]})
    checkpoint('execution')
    shared = dict(seed=seed, reference_train=reference_train, reference_val=reference_validation,
                  train_y=train_y, validation_y=validation_y)
    selected, score, candidates = run_planned_candidates(
        plan, profile, train_raw, validation_raw, out=out/'execution', **shared)
    checkpoint('validation_review')
    decision, revision = review_validation(plan, profile, candidates, out/'review', planner)
    if revision:
        checkpoint('revision_execution', scientific_revision_rounds=1)
        challenger, revised_score, revised_records = run_planned_candidates(
            revision, profile, train_raw, validation_raw, out=out/'review'/'execution',
            allow_all_failed=True, **shared)
        candidates.extend(revised_records)
        if challenger is not None and revised_score > score:
            selected, score = challenger, revised_score
    save(out/'execution'/'execution_report.json', {
        'status':'completed', 'models':candidates, 'selected_candidate':selected['configuration']['id'],
        'selection_metric':plan['selection_metric'], 'test_accessed':False})
    config=selected['configuration'];model=selected['model']
    save(out/'experiments.json',candidates)
    # Selection is complete. Only the winner and frozen evaluators now transform/test held-out rows.
    checkpoint('evaluation',selected_candidate=config['id'],test_accessed=True)
    test_raw=[subset(v,te) for v in raw]
    xs=[assemble(a,b,p.transform(t),splits,len(ids)) for a,b,p,t in
        zip(selected['train_x'],selected['validation_x'],selected['processors'],test_raw)]
    references=[assemble(a,b,p.transform(t),splits,len(ids)) for a,b,p,t in
                zip(reference_train,reference_validation,reference_processors,test_raw)]
    numeric_labels=None if labels is None else encoder.transform(labels)
    z=encode_batched(model,xs)
    joint,clusters,analysis=downstream(z,tr,va,te,references,numeric_labels,seed,config['fusion']['method'])
    test_retrieval=retrieval(z[0][te],z[1][te])
    torch.manual_seed(seed+900)
    random_model=PlannedDualEncoder([x.shape[1] for x in xs],config,0 if train_y is None else len(encoder.classes_))
    random_z=encode_batched(random_model,[x[te] for x in xs])
    shuffled=np.random.default_rng(seed+11).permutation(len(te))
    results={'dataset':cfg['name'],'objective':cfg['objective'],'seed':seed,'schema_version':'2.0',
        'selected_candidate':config['id'],'selected_method':config['method'],'selected_configuration':config,
        'validation_selection_score':score,'selection_metric':plan['selection_metric'],
        'planner_backend':plan['planner_backend'],'planner_execution':plan['planner_execution'],
        'scientific_revision_rounds':int(revision is not None),'validation_review':decision,'samples':{'source':cfg['total_source_samples'],'used':len(ids),**{k:len(v) for k,v in splits.items()}},
        'retrieval':test_retrieval,'downstream':analysis,'controls':{'untrained_encoder_retrieval':retrieval(*random_z),
          'shuffled_pair_retrieval':retrieval(z[0][te],z[1][te][shuffled])},
        'prediction_target_domain':'fixed_reference_v1: shared training-fitted standardized SVD features',
        'elapsed_seconds':time.monotonic()-start,
        'limitations':['One validation review with at most one revised candidate.',
          'Single split/seed; no statistical or clinical validity is established.',
          'Small CPU encoders trained from scratch; no pretrained foundation model.',
          'Exact duplicate content and supplied groups are split together; absent patient/study groups remain a limitation.',
          'Cross-modal prediction concerns fixed reduced reference features, not raw measurements.',
          'Complete paired inputs and exactly two modalities are required.']}
    if plan['planner_execution']=='injected':
        results['limitations'].insert(0,'Injected test planner: this run is not evidence of live AI planning.')
    split_names=np.empty(len(ids),dtype='<U10')
    for key,indices in splits.items():split_names[indices]=key
    np.savez_compressed(out/'representations.npz',ids=ids,split=split_names,modality_a=z[0],modality_b=z[1],joint=joint,clusters=clusters)
    np.savez_compressed(out/'transformed_features.npz',a=xs[0],b=xs[1])
    np.savez_compressed(out/'reference_features.npz',a=references[0],b=references[1])
    shutil.copy2(selected['directory']/'model.pt',out/'model.pt')
    shutil.copy2(selected['directory']/'preprocessors.pkl',out/'preprocessors.pkl')
    save(out/'preprocessing.json',selected['preprocessing'])
    if encoder is not None:save(out/'label_classes.json',encoder.classes_.tolist())
    save(out/'provenance.json',{'inputs':provenance,'python':platform.python_version(),'platform':platform.platform(),
         'versions':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','torch','pillow','h5py']}})
    save(out/'results.json',results)
    from .exports import export_tables
    export_tables(out)
    evaluation=out/'evaluation';evaluation.mkdir()
    for name in ['results.json','clustering.csv','retrieval.csv']:shutil.copy2(out/name,evaluation/name)
    for name in ['model.pt','preprocessors.pkl','preprocessing.json','transformed_features.npz','representations.npz']:
        shutil.copy2(out/name,out/'execution'/name)
    for name in ['splits.json','provenance.json']:shutil.copy2(out/name,inspection/name)
    checkpoint('interpretation')
    from .interpretation import interpret_results
    interpret_results(out, planner=planner)
    checkpoint('reporting')
    plot_embedding(joint,clusters,split_names,out/'embedding.png')
    generate_report(out,cfg,plan,results,candidates,selected['preprocessing'])
    print(f"Completed {config['id']}; saved {out}",flush=True)
    return results


def run(manifest,output,seed=42,epochs=35,*,backend='codex',planner=None):
    if backend=='policy':
        from .legacy_pipeline import run as legacy_run
        return legacy_run(manifest,output,seed,epochs,backend='policy')
    if backend!='codex':raise ValueError('Planner must be codex or explicit policy baseline')
    out=Path(output).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):raise FileExistsError(f'Output must be new or empty: {out}')
    if type(seed) is not int or not 0<=seed<2**32:raise ValueError('Seed must be in 0..2**32-1')
    if type(epochs) is not int or not 1<=epochs<=1000:raise ValueError('Epoch ceiling must be 1..1000')
    out.mkdir(parents=True,exist_ok=True)
    state={'schema_version':'2.0','status':'running','stage':'starting','dataset_manifest':str(Path(manifest).resolve()),
           'planner_backend':backend,'seed':seed,'max_epochs':epochs,'test_accessed':False,'events':[],
           'scientific_revision_rounds':0,
           'artifacts':{'profile':'inspection/profile.json','plan':'planning/modeling_plan.json',
                        'execution':'execution/execution_report.json','evaluation':'evaluation/results.json',
                        'representations':'execution/representations.npz','report':'generated_report.md'}}
    def checkpoint(stage,**updates):
        state.update(stage=stage,**updates)
        state['events'].append({'stage':stage,'timestamp_utc':datetime.now(timezone.utc).isoformat()})
        save(out/'pipeline.json',state)
    checkpoint('starting')
    try:result=_run(manifest,out,seed,epochs,planner,checkpoint)
    except (Exception,KeyboardInterrupt) as exc:
        failure={'status':'failed','stage':state['stage'],'error_type':type(exc).__name__,'message':str(exc)}
        save(out/'validation_error.json',failure);checkpoint(state['stage'],status='failed',error=failure)
        raise
    checkpoint('completed',status='completed')
    return result


def main(argv=None):
    from .cli import run_main
    return run_main(argv)

if __name__=='__main__':raise SystemExit(main())
