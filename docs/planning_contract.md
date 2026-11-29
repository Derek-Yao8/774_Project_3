# AI planning and execution contract

The agent executes one initial plan and one validation review. The review can stop or propose one changed candidate. Both submitted biomedical runs used the live Codex planner and exercised revision.

## Authority and execution

`multimodal-run` and `multimodal-plan` now default to the Codex backend used by
Projects 1 and 2.
Planner failures never fall back silently. A response can decline or request
clarification. An invalid structured response gets one correction attempt; this
is schema repair, not a model-improvement loop.

The planner receives the user's objective and training-only profile. Its response
uses the existing Project 2 envelope (`status`, `explanation`, `plan_json`,
`questions`). A ready `plan_json` must contain exactly `schema_version: "2.0"`,
`task`, `reason`, and one or two `candidates`. Task, train/validation/test split,
seed, and evaluation criteria are controlled outside the model's response.

Each candidate contains:

| Field | What execution does |
|---|---|
| `id` | Creates a safe, distinct artifact folder; path traversal and duplicate IDs are rejected |
| `method` | Selects paired InfoNCE, InfoNCE plus reconstruction, aligned autoencoding, or paired InfoNCE plus classification cross-entropy |
| `preprocessing` | Fits and applies one ordered, named specification per modality |
| `encoders` | Instantiates the selected architecture and hidden width independently per view |
| `fusion` | Uses normalized mean or normalized concatenation for joint representations, classification, and clustering |
| `latent_dim` | Controls each view's learned projection width; concatenation doubles the joint width |
| `training` | Controls epochs, batch size, AdamW learning rate/weight decay, patience, temperature, and relevant loss weights |
| `reason` | Records scientific rationale; cannot change executable behavior |

## Preprocessing choices

- **Images:** retain decoded pixels or fit SVD; optional train-fitted
  standardization for linear/MLP encoders. EXIF correction, grayscale, and 32x32
  resizing remain a fixed input-decoding contract.
- **Text:** TF-IDF directly or TF-IDF plus SVD; vocabulary budget, unigram/bigram
  range, component count, and standardization are selected in the plan.
- **RNA:** library normalization to 10,000 plus log1p, or log1p without library
  normalization; a selected training-variable gene count, optional SVD, and scaling.
- **ATAC:** count-based or binary TF-IDF; selected training-variable peak count,
  optional SVD, and scaling. IDF is learned from training cells only.
- **Numeric tables:** retain numeric features, optionally apply SVD and scaling.

Feature budgets are at most 2,000; SVD dimensions are zero (disabled) or 2..128
and must be smaller than the training sample count and available feature width.
Text vocabulary size is a maximum; an actual vocabulary too small for the chosen
SVD dimension causes a recorded execution failure, never silent clipping.
RNA/ATAC selected-feature counts are checked against the training profile and
again against the fitted data.

## Encoder and objective compatibility

Available encoders are a linear projection, a two-layer MLP with a 16..256 hidden
width, and an image CNN with a planner-selected hidden projection width. Linear
encoders use `hidden_dim: 0`, explicitly indicating no hidden layer. The CNN
requires unstandardized, unreduced image pixels. The per-view latent dimension
is 2..128. Pretrained/foundation models are not implemented in this CPU catalog.

| Method | Active weighted terms |
|---|---|
| `contrastive` | Paired symmetric InfoNCE only |
| `contrastive_reconstruction` | Paired InfoNCE plus positive reconstruction weight |
| `aligned_autoencoder` | Positive reconstruction and paired-alignment weights; no InfoNCE |
| `supervised_contrastive` | Paired InfoNCE plus positive classification weight; requires a classification task and explicit labels |

Unused weights must be zero. Temperature is unused for aligned autoencoding and
must have its documented placeholder value of 0.15. These constraints prevent a
plan from claiming a setting that cannot affect the selected method. Every
encoder/preprocessing choice also carries a rationale and exact modality name.

## Fair validation across differing preprocessing

Candidate reconstruction losses are not compared across feature domains.
Cross-modal prediction is evaluated against a **frozen shared reference space**:
the original train-fitted modality features, SVD, and standardization. Every
candidate sees the same reference targets, regardless of its own preprocessing.
Retrieval and classification retain fixed validation metrics as well.

`run_planned_candidates` accepts training and validation inputs only. It does not
accept test arrays. The winning candidate's processors and the frozen reference
processors transform the test observations only after selection is complete.
Data ingestion still validates pairing and duplicate groups across the input;
that validation is distinct from fitting or predictive test evaluation.

## Audit artifacts

Each candidate saves its proposed/applied configuration, fitted preprocessors,
feature dimensions, optimizer values, per-epoch batch sizes and loss components,
checkpoint, and validation score. The selected checkpoint embeds the full
configuration, allowing architecture reconstruction rather than assuming a fixed
24-dimensional MLP. `reference_features.npz` records the common evaluation target
space separately from `transformed_features.npz` (the winner's model inputs).

Injected test planners are labeled `planner_execution: "injected"`. Submitted
ROCOv2 and PBMC runs record `planner_execution: "live_codex"`.

## Validation review

The reviewer receives initial configurations, candidate status, training-loss
trajectories, and validation scores. It returns either a stop explanation or
exactly one revised candidate with a fresh identifier and a changed executable
setting. The revised plan passes the same compatibility and budget checks.
Each response can receive one schema-correction attempt. A clarification request
or repeated invalid response stops execution with recorded failure evidence.

The revision uses the same training and validation partitions, seed, reference
targets, and selection metric. A strictly higher validation score replaces the
initial winner. Ties or failed revised candidates retain the initial winner.
No second scientific revision is requested. Review artifacts include
`review/validation_evidence.json`, `decision.json`, optional
`revised_plan.json`, and `review/execution/`.

The completed experiments reuse a previously examined split protocol.
Evaluation supports exploratory performance claims on these subsets.

## Final interpretation boundary

After selection and test evaluation, a separate reporting-only AI call receives
saved results, candidate comparisons, preprocessing, and the plan. Four findings
cover the objective, model comparison, downstream results, and limitations. Each
requires valid JSON-pointer evidence references. One structural repair is allowed.
No returned field can change a model or metric. Reference validation checks that
evidence exists, not that every prose claim logically follows from it. Failures
are saved and the generated report explicitly identifies its template fallback.
