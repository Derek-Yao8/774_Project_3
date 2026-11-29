"""Download a bounded, deterministic ROCOv2 subset; no clinical labels invented."""
import argparse, concurrent.futures, hashlib, json, time, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = '80ffeef4eb8d34d27cb5c2815305f1d8aee8a83c'
def get(url):
    for attempt in range(4):
        try:
            return subprocess.run(['curl','-sS','-L','--fail','--max-time','60',url],check=True,capture_output=True).stdout
        except Exception:
            if attempt == 3: raise
            time.sleep(2 ** attempt)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--samples', type=int, default=600); a = p.parse_args()
    dest = ROOT / 'data/roco'; (dest / 'images').mkdir(parents=True, exist_ok=True)
    items = []
    for offset in range(0, a.samples, 100):
        url = ('https://datasets-server.huggingface.co/rows?dataset=eltorio%2FROCOv2-radiology'
               f'&config=default&split=train&offset={offset}&length={min(100,a.samples-offset)}')
        payload = json.loads(get(url)); items.extend(v['row'] for v in payload['rows'])
    def save(row):
        source = row['image']['src']
        if REVISION not in source: raise RuntimeError('Dataset revision changed; review provenance before downloading')
        path = dest / 'images' / (row['image_id'] + '.jpg')
        if not path.exists(): path.write_bytes(get(source))
        return {'id': row['image_id'], 'image': str(path.relative_to(dest)), 'text': row['caption'],
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(save, items))
    (dest / 'pairs.json').write_text(json.dumps(rows, indent=2))
    (dest / 'provenance.json').write_text(json.dumps({'dataset':'ROCOv2', 'mirror':'eltorio/ROCOv2-radiology',
        'revision': REVISION, 'selection':f'First {a.samples} rows of source training split; internal train/validation/test split follows',
        'source':'https://zenodo.org/records/8333645', 'license_note':'Mirror lists CC-BY-NC-SA-4.0; original article/image rights also apply.',
        'samples':len(rows)}, indent=2))
    manifest = {'name':'ROCOv2 CPU subset', 'objective':'Learn paired representations for bidirectional image-caption retrieval',
        'task':'retrieval', 'source':'https://zenodo.org/records/8333645', 'modalities':[
        {'name':'image','kind':'image','path':'../data/roco/pairs.json','field':'image'},
        {'name':'caption','kind':'text','path':'../data/roco/pairs.json','field':'text'}]}
    (ROOT/'configs/roco.json').write_text(json.dumps(manifest, indent=2))
    print(f'Saved {len(rows)} real image-caption pairs', flush=True)
if __name__ == '__main__': main()
