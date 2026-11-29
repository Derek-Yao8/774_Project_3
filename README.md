# Project 3: Multimodal Representation Learning Agent

Project 3 follows Projects 1 and 2's package organization and AI-planner/tool
separation. The current implementation connects a structured AI plan to actual
modality preprocessing, encoders, fusion, learning objectives, and training
settings. Plans are independently validated before execution.

Both live CPU experiments are complete. The planner reviews validation results
and can train one revised configuration. The highest validation score wins,
with ties favoring the original candidate.

The submission is `project3_live_submission.zip`. Read [report.pdf](report.pdf),
[generated_report_1.pdf](generated_report_1.pdf), and
[generated_report_2.pdf](generated_report_2.pdf). Complete measured evidence is
in [outputs/live_submission](outputs/live_submission).

## Install and prepare datasets

From this project directory, using Python 3.11 or newer and `curl`:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,monitoring]'
.venv/bin/python scripts/setup_datasets.py
```

Setup downloads/verifies the public sources against recorded SHA-256 checksums
and refuses to overwrite mismatching files. All data and environments are local
to Project 3. Projects 1 and 2 are not imported or modified.

The existing data comprise 600 actual ROCOv2 image-caption pairs and the public
10x granulocyte-sorted 10k paired RNA/ATAC matrix. The PBMC experiment
sampled 1,800 of its 11,909 cells. See [data provenance](data/README.md). Existing
test scores have been inspected; they should not be treated as a new untouched
final evaluation for future agent development.

## Run the agent

The normal backend now uses the same ChatGPT-authenticated Codex CLI adapter as
Project 2. It requires an available authenticated CLI and network access. Model
training remains on local CPU. There is no silent policy or API-key fallback.

```sh
.venv/bin/multimodal-run configs/roco.json --objective "Retrieve paired radiology images and captions" --task retrieval --out outputs/new_ai_run --max-epochs 35
```

AI selects compatible preprocessing, per-view encoder architecture and width,
fusion, latent dimension, learning objective, and training hyperparameters. The
executor independently checks the plan and records the actual applied settings.
The current flow is inspection -> AI plan -> validation -> candidate
preprocessing/training -> AI validation review -> optional revised training ->
final validation selection -> held-out evaluation -> report.

Run both configured datasets, or inspect the commands without invoking a model:

```sh
.venv/bin/python scripts/run_submission.py --out outputs/new_ai_experiments
.venv/bin/python scripts/run_submission.py --dry-run
```

The runner defaults to AI planning. It creates named generated reports and a
summary of the executed configurations. Review evidence, the stop/revise rationale, and any revised training artifacts are saved under `review/`. `scripts/run_project.py` combines
dataset setup and the two runs; `--skip-download` verifies cached source data.

Inspect inputs or plan separately:

```sh
.venv/bin/multimodal-profile configs/roco.json --out outputs/inspection
.venv/bin/multimodal-plan outputs/inspection/profile.json --out outputs/planning
```

Choose a new output directory for each run. Nonempty directories are protected
against overwrite. After installation and authentication, one command prepares
the two datasets and runs the complete workflow:

```sh
.venv/bin/python scripts/run_project.py --out outputs/new_complete_run
```

## Decision contract

See [the expanded executable contract](docs/planning_contract.md) for exact fields,
compatibility rules, supported transformations, and validation limits.

The AI can select:

- image pixels/SVD, text TF-IDF/SVD and vocabulary/ngram settings, RNA
  library-log or log-count transformations, count/binary ATAC TF-IDF, feature
  counts, optional SVD, and train-fitted standardization,
- linear, MLP, or compatible image-CNN encoders and hidden/latent dimensions,
- normalized mean or concatenated joint representations,
- paired contrastive, contrastive/reconstruction, aligned-autoencoder, or labeled
  paired-contrastive/classification objectives,
- epoch ceiling, batch size, learning rate, weight decay, early-stopping patience,
  temperature, and method-relevant loss weights.

The catalog is bounded. Image decoding is fixed to EXIF-corrected 32x32 grayscale,
pretrained foundation-model fine-tuning and missing-view fusion are unsupported.
All fitted quantities use training observations. For fair comparison across
preprocessors, cross-modal validation uses a common, frozen reference target
space. Candidate reconstruction losses in different spaces never select winners.

A rejected/invalid response cannot silently become a policy plan. One response
repair is permitted. Repairing JSON/scientific compatibility is not a scientific
revision after seeing training results. Injected testing backends are labeled as
such and are never reported as live model calls.

## Layout and saved artifacts

```text
multimodal_agent/       data, profile, planning, execution, models, trainer,
                       preprocessing, evaluation, pipeline, reporting
scripts/               setup_datasets, run_submission, verify_outputs, packaging
tests/                 inspection, planning, execution, pipeline and backend tests
docs/                  design and code-reuse records
configs/               paired dataset manifests
data/                  source metadata and ignored raw downloads
outputs/               local runs (ignored)
submission/run_config.json  objectives and resource settings for both datasets
```

A fresh AI run retains `inspection/`, `planning/attempt_*`,
`execution/<candidate_id>/`, `evaluation/`, a `pipeline.json` ledger, and reports.
Per-candidate artifacts include `configuration.json`, fitted preprocessors,
`preprocessing.json`, `model.pt`, `history.json`, and `execution_report.json`.
The winning checkpoint contains the architecture configuration. Root aliases
provide representations, model-input features, common reference features,
preprocessors, split IDs, provenance, and measured results.

See [workflow implementation](docs/pipeline_implementation.md) and
[code reuse](docs/code_reuse.md).

## Provide your own data

A manifest contains `name`, `objective`, optional `task`, and exactly two ordered
`modalities`. paths are relative to the manifest. Supported kinds are `image`,
`text`, `rna`, `atac`, and `tabular`. Numeric NPZ inputs contain a sample-by-feature
array `X` and identical ordered unique `ids` in both views. RNA/ATAC require
nonnegative counts. Standard 10x H5 files support `feature_type` selection.
Images/text use JSON records containing `id`, `image` (relative path) and/or
`text`; `field` can override the column name.

Optional ordered metadata supplies `id`, patient/study `group`, and `label`.
Classification requires explicit labels and at least two training classes.
At least 40 complete pairs and sufficient independent groups are needed. Exact
repeated content and supplied groups remain in one split. Group splitting is
not class-stratified. Unknown patient/study groups, particularly in the ROCO
mirror, remain an evaluation limitation.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/setup_datasets.py --verify-only
.venv/bin/python scripts/verify_outputs.py --results-root outputs/live_submission
```

Tests exercise actual transformations, encoder/fusion dimensions, optimizer
settings, loss weights/temperature, early stopping, common reference targets,
checkpoint reloads, and an end-to-end injected-planner run. Mocked tests make no
network/model calls and are not biomedical evidence. The output verifier also
supports configuration-bearing checkpoints from new runs.

## Packaging and verification scope

```sh
.venv/bin/python scripts/package_live.py
```

This packages current source, documentation, and saved live-run evidence.
Raw datasets are acquired with the setup script. Codex authentication and
network access are required for new AI planning calls. See
[verification](docs/verification.md) for completed checks and remaining
reproducibility limitations.

## Editing the project report

Edit [report.md](report.md), then run:

```sh
.venv/bin/python scripts/render_report.py
.venv/bin/python scripts/package_live.py
```

The renderer preserves explicit page breaks and checks the four-page limit. Review the rendered PDF after edits.

## Final AI interpretation

The current AI pipeline interprets final results after model selection and test
evaluation. The reporting-only reviewer explains objective performance, candidate
comparisons, downstream findings, and limitations using saved evidence. Its inputs,
responses, evidence references, and status are recorded in `interpretation/`.
It cannot change training or selection. If unavailable, the report labels its
rule-based fallback. Existing saved runs can be interpreted without retraining:

```bash
.venv/bin/python scripts/interpret_saved.py --results-root outputs/live_submission
```

Completed interpretations are reused. `--retry-failed` archives failed attempts
before retrying. The submitted runs received this final review after their original
experiments; their measured outputs are unchanged.
