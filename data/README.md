# Public biomedical data

Run `python scripts/setup_datasets.py` from the project root. Use `--verify-only`
to check the cached data without network access. The script adapts Project 2's
SHA-256 verification and refusal to overwrite mismatching data. Files are local
to Project 3; no sibling-project data are used.

- `roco/pairs.json` and `roco/images/`: first 600 source-training image/caption
  pairs from ROCOv2's public mirror, revision
  `80ffeef4eb8d34d27cb5c2815305f1d8aee8a83c`. These are not official held-out
  benchmark samples. See the manifest and generated reports for split limitations.
- `pbmc_multiome.h5`: public 10x granulocyte-sorted 10k RNA/ATAC matrix;
  the submitted run used a seeded 1,800-cell subset of its 11,909 cells.
- `checksums.json`: recorded SHA-256 hashes of the 602 scientific input files.
- `dataset_manifest.json`: sources, subset policy, and licensing notes.

Raw data are excluded from the portable submission. Re-download them using the
setup script and respect the original publisher/image licensing terms.
