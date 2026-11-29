"""Project 2-style commands, with machine-readable input failures and legacy aliases."""
import argparse
import json
from pathlib import Path
import tempfile
from .contracts import save
from .data import load_manifest, split_indices
from .planning import infer_task


def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('dataset', nargs='?', type=Path, help='Paired dataset JSON manifest')
    parser.add_argument('--manifest', type=Path, help='Legacy spelling for the positional manifest')
    parser.add_argument('--objective', help='Override the manifest objective')
    parser.add_argument('--task', choices=['retrieval','clustering','classification','prediction'])
    parser.add_argument('--out','--output', dest='out', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=42)
    return parser


def resolve_manifest(args, parser):
    if (args.dataset is None) == (args.manifest is None):
        parser.error('Provide a positional dataset manifest or --manifest, but not both')
    return (args.dataset or args.manifest).resolve()


def with_objective(path, objective, task, callback):
    if objective is None and task is None:
        return callback(path)
    cfg = json.loads(path.read_text())
    if objective is not None:
        if not objective.strip(): raise ValueError('Objective must not be blank')
        cfg['objective'] = objective
        cfg['task'] = infer_task(objective,cfg.get('task','clustering'))
    if task is not None: cfg['task'] = task
    for modality in cfg['modalities']:
        modality['path'] = str((path.parent/modality['path']).resolve())
    if cfg.get('metadata'): cfg['metadata'] = str((path.parent/cfg['metadata']).resolve())
    with tempfile.TemporaryDirectory() as directory:
        manifest = Path(directory)/'manifest.json'
        save(manifest,cfg)
        return callback(manifest)


def run_main(argv=None):
    parser = parser_for('Run the complete multimodal representation learning workflow')
    parser.add_argument('--max-epochs','--epochs',dest='epochs',type=int,default=35)
    parser.add_argument('--planner',choices=['policy','codex'],default='codex')
    parser.add_argument('--device',choices=['cpu'],default='cpu')
    args=parser.parse_args(argv)
    manifest=resolve_manifest(args,parser)
    from .pipeline import run
    try:
        with_objective(manifest,args.objective,args.task,
                       lambda source: run(source,args.out,args.seed,args.epochs,backend=args.planner))
    except (ValueError,OSError,KeyError,TypeError,RuntimeError,ImportError) as exc:
        print(f'Workflow failed: {exc}')
        return 2
    return 0


def profile_main(argv=None):
    parser=parser_for('Inspect the training partition without fitting models')
    args=parser.parse_args(argv)
    manifest=resolve_manifest(args,parser)
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error('Output must be new or empty to avoid mixing runs')
    args.out.mkdir(parents=True,exist_ok=True)
    try:
        def inspect(source):
            from .profile import profile_dataset,render_summary
            cfg,raw,ids,labels,groups,provenance=load_manifest(source,args.seed)
            splits=split_indices(groups,args.seed)
            profile=profile_dataset(cfg,raw,labels,splits['train'])
            save(args.out/'profile.json',profile)
            (args.out/'profile.md').write_text(render_summary(profile),encoding='utf-8')
            save(args.out/'splits.json',{k:ids[v].tolist() for k,v in splits.items()})
            save(args.out/'provenance.json',{'inputs':provenance})
        with_objective(manifest,args.objective,args.task,inspect)
    except (ValueError,OSError,KeyError,TypeError,RuntimeError,ImportError) as exc:
        save(args.out/'validation_error.json',{'status':'input_error','error_type':type(exc).__name__,'message':str(exc)})
        print(f'Input could not be profiled: {exc}')
        return 2
    print(f'Profile written to {args.out.resolve()}')
    return 0

main=run_main
