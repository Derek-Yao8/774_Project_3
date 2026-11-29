# Agent implementation

The package follows Projects 1 and 2's separation of AI planning, independently
validated tool execution, evaluation, and reporting.

1. `data.py` validates paired inputs and constructs grouped train, validation,
   and test partitions. `profile.py` summarizes training observations.
2. `planning.py` requests one or two candidate workflows from Codex and validates
   preprocessing, encoders, fusion, losses, and training settings.
3. Train-fitted reference features provide common cross-modal prediction targets.
4. `execution.py` fits each candidate's preprocessing on training observations.
   `trainer.py` trains the selected architecture and retains its best validation
   checkpoint. Candidate selection uses the objective's fixed validation metric.
5. `review_validation` supplies configurations and training/validation histories
   to the planner. It can stop or propose one revised candidate.
6. A revision is trained using the same partitions and selection criterion.
   The original winner is retained on a tie or failed revision.
7. After final selection, the winner transforms test observations. `evaluation.py`
   computes cross-modal prediction and clustering, plus classification when labels
   exist. Retrieval is evaluated in both directions.
8. `interpretation.py` asks AI to interpret frozen final results, controls, candidate
   comparisons, and preprocessing. It has reporting authority only.
9. `reporting.py` combines measured findings with the validated AI narrative.
   `pipeline.json` records stages, completion or failure, and test-evaluation access.

## Decision boundaries

AI selects from the implemented preprocessing, encoder, fusion, and objective
catalog and chooses training settings and a review action. Python controls
input validation, splits, compatible parameter ranges, evaluation metrics,
candidate comparison, checkpoint selection, and report assembly.
Image ingestion always produces EXIF-corrected 32 by 32 grayscale pixels.
Exactly two complete paired modalities are required.

## Saved evidence

- `planning/modeling_plan.json` contains the validated initial plan.
- `execution/<id>/` contains configurations, preprocessing state, checkpoints,
  applied settings, and training histories.
- `review/` contains the evidence supplied to AI, its decision, and revision artifacts.
- `experiments.json` contains initial and revised candidate results.
- `model.pt` contains the winning weights and architecture configuration.
- `transformed_features.npz` contains winner inputs. `reference_features.npz`
  contains the shared evaluation targets.
- `representations.npz` contains sample IDs, splits, per-view and joint embeddings,
  and cluster assignments.
- `results.json`, CSV files, and generated reports contain final analyses.

See [verification](verification.md) for measured outcomes and verification scope.

Final interpretation evidence, prompts, responses, and status are saved under
`interpretation/`. Structure and evidence references are checked with one repair
attempt. These checks do not prove every natural-language claim; AI narrative
remains subject to review. An unavailable reviewer is recorded explicitly and
the report uses a labeled rule-based summary, preserving computed results.
