"""Project 2-style acquisition with checksum verification and no mismatching overwrite."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    # Reused from Project 2 scripts/setup_datasets.py.
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def verify(data, expected):
    missing=[]
    for relative, checksum in expected.items():
        path=data/relative
        if not path.exists(): missing.append(relative)
        elif digest(path) != checksum:
            raise ValueError(f'Checksum mismatch; refusing to overwrite {path}')
    return missing


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args(argv)
    data=ROOT/'data'
    expected=json.loads((data/'checksums.json').read_text())
    missing=verify(data,expected)
    if args.verify_only and missing:
        raise ValueError('Missing datasets: '+', '.join(missing[:10]))
    if any(name.startswith('roco/') for name in missing):
        subprocess.run([sys.executable,str(ROOT/'scripts/fetch_roco.py'),'--samples','600'],check=True)
    if 'pbmc_multiome.h5' in missing:
        data.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=data) as directory:
            downloaded=Path(directory)/'pbmc_multiome.h5'
            url=json.loads((ROOT/'configs/pbmc.json').read_text())['source']
            subprocess.run(['curl','-L','--fail','--retry','2',url,'-o',str(downloaded)],check=True)
            if digest(downloaded)!=expected['pbmc_multiome.h5']:
                raise ValueError('Downloaded PBMC content differs from the recorded SHA-256')
            downloaded.replace(data/'pbmc_multiome.h5')
    remaining=verify(data,expected)
    if remaining: raise ValueError('Dataset preparation incomplete: '+str(remaining[:10]))
    print(f'Verified all {len(expected)} dataset files against recorded SHA-256 checksums.')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
