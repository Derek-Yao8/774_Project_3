# Structure alignment and reused code

Project 3 follows the organization of `dimred_agent` (Project 1) and
`genmodel_agent` (Project 2). Its primary package is `multimodal_agent`.
The reuse is local copying/adaptation: running Project 3 never imports sibling
projects, edits their source, or depends on their environments or outputs.

| Prior source | Project 3 destination | Reuse and adaptation |
|---|---|---|
| Project 2 `genmodel_agent/profile.py::compute_profile` | `multimodal_agent/profile.py` | Reuses resource/backend inspection; selected device explicitly remains CPU |
| Project 2 `genmodel_agent/planning.py::require,text,number,fields,save` | `multimodal_agent/contracts.py` | Reuses strict JSON field, scalar type, range, and serialization guards |
| Project 2 `genmodel_agent/planner_backend.py` (itself adapted from Project 1) | `multimodal_agent/planner_backend.py` | Reuses ChatGPT-only authentication, read-only schema-constrained invocation, disabled tools, credential override filtering, and event capture |
| Project 2 planning response envelope and repair loop | `multimodal_agent/planning.py` | Adapts to paired representation methods, CPU epoch ceilings, and label compatibility; bounded to two response attempts |
| Project 2 `genmodel_agent/cli.py` and `pipeline.py` | `multimodal_agent/cli.py`, `pipeline.py` | Adapts positional input, `--objective`, `--out`, new-output protection, stage ledger, and machine-readable failure records |
| Project 2 `scripts/setup_datasets.py` | `scripts/setup_datasets.py` | Reuses chunked SHA-256 verification and refusal to overwrite mismatching source files; adapts acquisition to ROCOv2 and 10x Multiome |
| Project 2 `scripts/run_submission.py` | `scripts/run_submission.py` | Adapts JSON run config, fresh output directories, dry-run command inspection, and sequential subprocess execution |
| Project 2 submission organization | `scripts/package_live.py` | Packages current source, documentation, and complete live-run evidence |
| Project 1 `scripts/run_agent.py` convention | `scripts/run_agent.py` | Thin local script entry point for the full workflow |

Project 3 implements paired encoders, reconstruction/alignment/contrastive losses,
modality-specific preprocessing, joint fusion, retrieval, and cross-modal
prediction. The initial and review plans use the copied structured-response
adapter and independent validation conventions.

The review loop follows Project 2's validation-feedback design. It permits one
scientific revision and uses objective-specific validation evidence to retain or
replace the original winner. Both submitted datasets were executed with live
Codex planning and local CPU training.

Code reuse is by local copying and adaptation. Project 3 runs from its own
package and environment. The `mmagent` imports provide compatibility for saved
Python objects. The current submission packager is `scripts/package_live.py`.
