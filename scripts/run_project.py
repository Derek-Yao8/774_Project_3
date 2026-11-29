"""Compatibility entry point: prepare sources and run both datasets once."""
import argparse
from setup_datasets import main as setup
from run_submission import main as run_submission


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-download',action='store_true')
    parser.add_argument('--out',default='outputs/submission_rerun')
    parser.add_argument('--planner',choices=['policy','codex'],default='codex')
    parser.add_argument('--max-epochs',type=int,default=35)
    args=parser.parse_args(argv)
    setup(['--verify-only'] if args.skip_download else [])
    return run_submission(['--out',args.out,'--planner',args.planner,'--max-epochs',str(args.max_epochs)])

if __name__=='__main__':
    raise SystemExit(main())
