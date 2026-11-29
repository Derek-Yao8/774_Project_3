"""Execute a validated candidate plan; retain every attempt (Project 2 convention)."""
from pathlib import Path
import torch
from .contracts import save
from .trainer import train_candidate


def run_candidates(plan, train_x, validation_x, *, seed, train_y=None, validation_y=None, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates, winner, chosen = [], None, None
    best_score = -float('inf')
    for method in plan['candidates']:
        directory = out/method
        directory.mkdir()
        print(f'Training {method}', flush=True)
        try:
            model, record = train_candidate(
                method, train_x, validation_x, plan['task'], seed, train_y, validation_y,
                plan['budget']['candidate_epochs'])
            record['status'] = 'success'
            save(directory/'history.json', record['history'])
            torch.save({'state_dict': model.state_dict(), 'input_dims': [x.shape[1] for x in train_x],
                        'latent_dim': 24, 'classes': 0 if train_y is None else len(set(train_y)),
                        'method': method}, directory/'model.pt')
            if record['best_validation_score'] > best_score:
                winner, best_score, chosen = model, record['best_validation_score'], method
        except (RuntimeError, ValueError) as exc:
            record = {'method': method, 'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)}
        candidates.append(record)
        save(directory/'execution_report.json', record)
        # Incremental records survive a later candidate failure or interruption.
        save(out/'execution_report.json', {'status': 'running', 'models': candidates, 'test_accessed': False})
    status = 'completed' if winner is not None else 'failed'
    save(out/'execution_report.json', {'status': status, 'models': candidates, 'test_accessed': False,
                                      'selected_method': chosen, 'selection_metric': plan['selection_metric']})
    if winner is None: raise RuntimeError('All proposed methods failed; inspect execution/execution_report.json')
    return winner, best_score, chosen, candidates


def run_planned_candidates(plan,profile,train_raw,validation_raw,*,seed,reference_train,reference_val,
                           train_y=None,validation_y=None,out,allow_all_failed=False):
    """Preprocess and train each AI configuration. Test data are absent from this API."""
    import pickle
    from .planning import validate_plan, PLAN_FIELDS
    from .preprocessing import PlannedPreprocessor
    from .trainer import train_planned
    from .data import InputError
    # Revalidate at the execution boundary, before creating any candidate artifacts.
    validate_plan({k:plan[k] for k in PLAN_FIELDS},profile,plan['budget']['candidate_epochs'])
    out=Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):raise FileExistsError('Execution directory must be new or empty')
    out.mkdir(parents=True,exist_ok=True)
    candidates=[];winner=None;best_score=-float('inf');selected=None
    for config in plan['candidates']:
        directory=out/config['id'];directory.mkdir()
        save(directory/'configuration.json',config)
        print(f"Preparing and training {config['id']} ({config['method']})",flush=True)
        try:
            processors=[];tx=[];vx=[];steps=[]
            for view,spec,a,b in zip(profile['modalities'],config['preprocessing'],train_raw,validation_raw):
                pp=PlannedPreprocessor(view['kind'],spec,seed)
                tx.append(pp.fit_transform(a));vx.append(pp.transform(b));processors.append(pp)
                steps.append(pp.describe())
            with (directory/'preprocessors.pkl').open('wb') as f:pickle.dump(processors,f)
            save(directory/'preprocessing.json',steps)
            model,record=train_planned(config,tx,vx,plan['task'],seed,train_y=train_y,val_y=validation_y,
                                       reference_train=reference_train,reference_val=reference_val)
            record['status']='success';record['preprocessing']=steps
            save(directory/'history.json',record['history'])
            torch.save({'state_dict':model.state_dict(),'input_dims':record['input_dims'],
                        'latent_dim':config['latent_dim'],'classes':0 if train_y is None else len(set(train_y)),
                        'method':config['method'],'configuration':config},directory/'model.pt')
            if record['best_validation_score']>best_score:
                best_score=record['best_validation_score'];selected=config['id']
                winner={'model':model,'configuration':config,'processors':processors,'train_x':tx,'validation_x':vx,
                        'preprocessing':steps,'directory':directory}
        except (RuntimeError,ValueError) as exc:
            record={'candidate_id':config['id'],'method':config['method'],'configuration':config,'status':'failed',
                    'error_type':type(exc).__name__,'error':str(exc),'test_accessed':False}
        candidates.append(record);save(directory/'execution_report.json',record)
        save(out/'execution_report.json',{'status':'running','models':candidates,'selected_candidate':selected,'test_accessed':False})
    save(out/'execution_report.json',{'status':'completed' if winner else 'failed','models':candidates,
                                     'selected_candidate':selected,'test_accessed':False,
                                     'selection_metric':plan['selection_metric']})
    if winner is None and not allow_all_failed:raise InputError('All AI-planned candidates failed; inspect execution/execution_report.json')
    return winner,best_score,candidates
