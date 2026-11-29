"""Add a final AI interpretation to saved runs without training or changing results."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multimodal_agent.interpretation import interpret_results
from multimodal_agent.reporting import generate_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=Path('outputs/live_submission'))
    parser.add_argument('--retry-failed', action='store_true', help='Archive failed interpretation before retrying')
    args = parser.parse_args()
    for number, name in enumerate(('roco', 'pbmc'), 1):
        out = args.results_root/name
        record_path = out/'interpretation'/'interpretation.json'
        if record_path.exists() and args.retry_failed:
            previous = json.loads(record_path.read_text())
            if previous['status'] != 'completed':
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
                record_path.parent.rename(out/f'interpretation_failed_{stamp}')
        if record_path.exists():
            record = json.loads(record_path.read_text())
        else:
            record = interpret_results(out)
        if record['status'] != 'completed':
            raise RuntimeError(f'Interpretation unavailable for {name}: {record.get("error")}; inspect saved evidence before retrying')
        def read(name): return json.loads((out/name).read_text())
        generate_report(out, read('dataset_manifest.json'), read('plan.json'), read('results.json'),
                        read('experiments.json'), read('preprocessing.json'))
        for suffix in ('md', 'html', 'pdf'):
            filename = f'generated_report_{number}.{suffix}'
            shutil.copy2(out/f'generated_report.{suffix}', args.results_root/filename)
            shutil.copy2(out/f'generated_report.{suffix}', Path(__file__).resolve().parents[1]/filename)
        print(f'{name}: AI interpretation and reports saved', flush=True)

if __name__ == '__main__': main()
