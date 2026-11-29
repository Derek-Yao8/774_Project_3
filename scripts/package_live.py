from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import os
root=Path(__file__).resolve().parents[1]
os.chdir(root)
runs=Path('outputs/live_submission')
files=[Path('report.md'),Path('README.md'),Path('pyproject.toml'),Path('submission/run_config.json'),Path('data/README.md'),*Path('data').glob('*.json'),*Path('.').glob('requirements*.txt')]
for folder in ('multimodal_agent','mmagent','configs','scripts','tests',str(runs)):
    files.extend(p for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != '.DS_Store')
files.extend(p for p in Path('docs').iterdir() if p.suffix in ('.md','.json'))
target=Path('project3_live_submission.zip')
with ZipFile(target,'w',ZIP_DEFLATED) as z:
    for p in sorted(set(files)):
        z.write(p)
    for name in ['report.pdf','generated_report_1.pdf','generated_report_2.pdf']:
        z.write(runs/name,name)
with ZipFile(target) as z:
    assert z.testzip() is None
print(target,target.stat().st_size)
