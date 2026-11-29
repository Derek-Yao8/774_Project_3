"""Package saved experiments with Project 2's portable-results and checksum conventions.

Copies evidence without retraining or modifying original outputs. Stage folders for
historical runs are packaging views, not claims that the new pipeline ran them.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import unquote
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    # Adapted from Project 2's submission packaging helper.
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def check_links(directory):
    # Same relative Markdown-link validation used by Project 2.
    missing=[]
    for path in directory.rglob('*.md'):
        for link in re.findall(r'!?\[[^\]]*\]\(<?([^\s)>]+)>?\)',path.read_text()):
            if link.startswith(('http:','https:','#','mailto:')):continue
            target=path.parent/unquote(link.split('#')[0])
            if not target.exists():missing.append((str(path.relative_to(directory)),link))
    if missing:raise ValueError(f'Broken report links: {missing}')


def package_run(source,target):
    required=['results.json','representations.npz','model.pt','generated_report.pdf','generated_report.md']
    for name in required:
        if not (source/name).is_file():raise FileNotFoundError(source/name)
    # Exact root artifacts preserve the originally measured evidence and import paths.
    target.mkdir(parents=True,exist_ok=True)
    for path in source.iterdir():
        if path.is_file():shutil.copy2(path,target/path.name)
    stages={
        'inspection':['dataset_manifest.json','provenance.json','splits.json'],
        'planning':['plan.json'],
        'execution':['model.pt','preprocessors.pkl','preprocessing.json','transformed_features.npz','representations.npz','experiments.json'],
        'evaluation':['results.json','clustering.csv','retrieval.csv'],
    }
    for stage,files in stages.items():
        (target/stage).mkdir(exist_ok=True)
        for name in files:shutil.copy2(source/name,target/stage/name)
    shutil.copy2(source/'plan.json',target/'planning/modeling_plan.json')
    for record in json.loads((source/'experiments.json').read_text()):
        directory=target/'execution'/record['method'];directory.mkdir(exist_ok=True)
        (directory/'execution_report.json').write_text(json.dumps(record,indent=2)+'\n')
        if 'history' in record:(directory/'history.json').write_text(json.dumps(record['history'],indent=2)+'\n')
    (target/'packaging_record.json').write_text(json.dumps({
        'scope':'Historical experiment copied into the shared project layout; no retraining or new AI decisions.',
        'original_local_run':str(source.relative_to(ROOT)),
        'original_planner_backend':'policy',
        'source_snapshot':'../source_snapshot.zip',
        'stage_layout':'Derived from existing files during packaging, not a newly executed stage ledger.',
        'artifact_aliases':'Root copies and stage copies contain the same original evidence.'},indent=2)+'\n')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args(argv)
    dest=ROOT/'submission/results';manifest_path=ROOT/'submission/manifest.json'
    if args.verify_only:
        manifest=json.loads(manifest_path.read_text())
        for relative,expected in manifest['files'].items():
            path=ROOT/relative
            if not path.is_file() or path.stat().st_size!=expected['bytes'] or digest(path)!=expected['sha256']:
                raise ValueError('Missing or changed packaged artifact: '+relative)
        check_links(dest)
        print(f"Verified {len(manifest['files'])} packaged file checksums and report links.")
        return 0
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/'source_snapshot.zip').is_file():raise FileNotFoundError('Original experiment source snapshot is required')
    for i,name in enumerate(['roco','pbmc'],1):
        source=ROOT/f'outputs/dataset_{i}'
        if source.is_dir():
            package_run(source,dest/name)
        else:
            source=dest/name
            if not (source/'results.json').is_file():
                raise FileNotFoundError('Neither local original nor portable historical results exist: '+name)
        for ext in ['pdf','md','html']:
            target=dest/f'generated_report_{i}.{ext}'
            shutil.copy2(source/f'generated_report.{ext}',target)
            if ext in {'md','html'}:
                target.write_text(target.read_text().replace('embedding.png',f'{name}/embedding.png'),encoding='utf-8')
    for name in ['verification.json','requirements-tested.txt']:
        shutil.copy2(ROOT/name,dest/name)
    check_links(dest)
    include=[]
    for directory in ['multimodal_agent','mmagent','scripts','tests','configs','docs','submission']:
        include.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=manifest_path)
    for name in ['README.md','pyproject.toml','requirements.txt','requirements-tested.txt','requirements-macos-tested.txt',
                 'report.pdf','generated_report_1.pdf','generated_report_2.pdf','verification.json','.gitignore',
                 'data/README.md','data/checksums.json','data/dataset_manifest.json']:
        include.append(ROOT/name)
    include=sorted(set(include))
    manifest={'scope':'Portable Project 3 source and results; raw data, virtual environments and local outputs excluded.',
              'experiment_source':'submission/results/source_snapshot.zip',
              'files':{str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':digest(p)} for p in include}}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    archive=ROOT/'project3_submission.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in include+[manifest_path]:z.write(path,Path(ROOT.name)/path.relative_to(ROOT))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Archive integrity check failed')
    print(f'Packaged {len(include)+1} files; all report links resolve. {archive} ({archive.stat().st_size/1024/1024:.2f} MiB)')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
