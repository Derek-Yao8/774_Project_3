# Verification of the current agent

Checks refreshed on November 29, 2026.

## Automated checks

All 40 unit and integration tests pass. They exercise preprocessing, compatible
plan validation, loss settings, architectures, early stopping, checkpoint
reloads, and complete injected-planner runs with stop and revise decisions.
The test count and scope are saved in [test_results.json](test_results.json).

The saved-output verifier reloads both winning models, reproduces their
embeddings, recomputes retrieval scores, checks required output artifacts, and
checks the main report's four-page ceiling. Its record is
[verification.json](../outputs/live_submission/verification.json).

## Completed live experiments

Both datasets record the backend `codex_cli_chatgpt`, execution `live_codex`,
and one scientific revision. Training ran locally on CPU.

| Dataset | Data split | Review and selection | Held-out result |
|---|---|---|---|
| ROCOv2 | 360 train, 120 validation, 120 test | Stronger weight decay tied the original CNN/linear contrastive model. The original won the tie. | Mean bidirectional recall at one 0.08333, chance 0.00833 |
| PBMC RNA/ATAC | 1,080 train, 360 validation, 360 test | Weaker alignment worsened validation prediction error. The original linear aligned autoencoder won. | Cross-modal normalized MSE 0.86628, training-mean baseline 1 |

Plans, validation evidence, revision decisions, training histories, checkpoints,
representations, and metrics are in
[the live-run directory](../outputs/live_submission).
The main report has four pages; each dataset report has three pages including
a final AI interpretation.

## Reproducibility boundaries

The tests use injected planners to make behavior repeatable. The saved biomedical
experiments separately establish live AI execution. Fresh AI proposals can vary.
The experiments use one seed and a previously examined split protocol, so
independent cohorts and repeated seeds would strengthen generalization evidence.
Clustering is exploratory and cell identities have not been validated.

A fresh extraction and virtual-environment installation passed dependency checks,
CLI startup, all 32 tests, and reproduction of both saved models and retrieval
scores on November 19, 2026. See [clean-install verification](clean_install_verification.json).
Dataset downloads and live AI training were not repeated in this check.
New runs require dependency installation, authenticated Codex access, network
access for planning, and downloaded data. Interrupted runs preserve their
evidence and require a fresh output directory to restart.

Additional regression checks verify winning, tied, and failed revisions, saved winner artifacts, analytic bidirectional ridge prediction errors, and constant-target behavior. Single-feature ridge outputs are reshaped to match target arrays before error calculation.

On November 29, both saved experiments received live reporting-only AI interpretations
without retraining. Structure and evidence references were validated, and the prose
was reviewed against the recorded metrics. Earlier failed reporting attempts are
preserved separately. Model checkpoints, embeddings, and numerical results were unchanged.
