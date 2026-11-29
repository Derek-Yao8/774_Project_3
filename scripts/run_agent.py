"""Convenience entry point matching Project 1's scripts/run_agent.py."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from multimodal_agent.pipeline import main
if __name__=='__main__':
    raise SystemExit(main())
