"""Run both datasets in a new directory; adapted from Project 2's submission runner."""
import argparse
import json
from pathlib import Path
import subprocess
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('outputs/submission_rerun'))
    parser.add_argument('--device',choices=['cpu'],default='cpu')
    parser.add_argument('--planner',choices=['policy','codex'],default='codex')
    parser.add_argument('--max-epochs',type=int)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    out=args.out if args.out.is_absolute() else ROOT/args.out
    if out.exists(): parser.error('Choose a new output directory; existing runs are never overwritten.')
    config=json.loads((ROOT/'submission/run_config.json').read_text())
    commands=[]
    for name,cfg in config['runs'].items():
        manifest=ROOT/cfg['dataset']
        if not manifest.is_file():parser.error('Missing dataset manifest: '+str(manifest))
        spec=json.loads(manifest.read_text())
        for modality in spec['modalities']:
            if not (manifest.parent/modality['path']).is_file():
                parser.error('Missing dataset; run scripts/setup_datasets.py first')
        command=[sys.executable,'-m','multimodal_agent.pipeline',str(manifest),
                 '--objective',cfg['objective'],'--task',cfg['task'],'--out',str(out/name),
                 '--device',args.device,'--planner',args.planner or cfg['planner'],
                 '--max-epochs',str(args.max_epochs if args.max_epochs is not None else cfg['max_epochs']),
                 '--seed',str(cfg['seed'])]
        commands.append(command)
    if args.dry_run:
        for command in commands: print(json.dumps(command))
        return 0
    for command in commands:subprocess.run(command,cwd=ROOT,check=True)
    for i,name in enumerate(config['runs'],1):
        for ext in ['pdf','md','html']:
            source=out/name/f'generated_report.{ext}'
            target=out/f'generated_report_{i}.{ext}'
            shutil.copy2(source,target)
            if ext in {'md','html'}:
                target.write_text(target.read_text().replace('embedding.png',f'{name}/embedding.png'),encoding='utf-8')
    sys.path.insert(0,str(ROOT))
    from multimodal_agent.reporting import submission_report
    submission_report(ROOT,run_paths=[out/name for name in config['runs']],report_path=out/'report.pdf')
    print(f'Both workflows and summary reports completed: {out}')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
