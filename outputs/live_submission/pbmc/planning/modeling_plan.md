# Multimodal representation learning plan

Backend: codex_cli_chatgpt

Objective: Discover joint RNA/ATAC structure and predict paired modalities without cell-type labels

Discover joint RNA/ATAC structure without labels while supporting paired-modality prediction. Compare two compact workflows within CPU limits. Fit feature selection, normalization statistics, SVD, and scaling on training only. Select checkpoints and the winning candidate using negative cross-modal normalized MSE on the fixed reference targets; candidate reconstruction losses are not comparable selection scores. Evaluate the final test split once. No biological clustering accuracy or prediction performance is assumed.

Selection: negative validation mean cross-modal normalized MSE on frozen reference targets. Equal scores favor the earlier candidate.

## aligned_linear (aligned_autoencoder)

A compact linear baseline combines reconstruction with explicit paired embedding alignment. This suits shared continuous variation and cross-modal prediction without requiring each cell to be distinguishable from every other cell. Reconstruction discourages collapsed embeddings, though excessive alignment can suppress modality-specific biology. A nonlinear contrastive alternative is included for comparison.

```json
{
  "id": "aligned_linear",
  "method": "aligned_autoencoder",
  "reason": "A compact linear baseline combines reconstruction with explicit paired embedding alignment. This suits shared continuous variation and cross-modal prediction without requiring each cell to be distinguishable from every other cell. Reconstruction discourages collapsed embeddings, though excessive alignment can suppress modality-specific biology. A nonlinear contrastive alternative is included for comparison.",
  "preprocessing": [
    {
      "name": "rna",
      "method": "library_log1p",
      "features": 1500,
      "components": 64,
      "standardize": true,
      "ngram": 1,
      "reason": "Library normalization followed by log1p reduces sequencing-depth and count-scale effects. Select 1500 features by training variance, then fit 64-component SVD and training-only scaling to provide compact, balanced encoder inputs. SVD can discard weak biological signals but reduces CPU cost and noise."
    },
    {
      "name": "atac",
      "method": "tfidf_counts",
      "features": 2000,
      "components": 64,
      "standardize": true,
      "ngram": 1,
      "reason": "Count TF-IDF reduces the influence of ubiquitous peaks while preserving count information. Select 2000 training-variable peaks and fit 64-component SVD plus training-only scaling. This is CPU-efficient but may retain depth-related variation and omit rare accessibility programs; no unsupported component-removal step is assumed."
    }
  ],
  "encoders": [
    {
      "name": "rna",
      "architecture": "linear",
      "hidden_dim": 0,
      "reason": "A linear projection limits parameters and overfitting with 1080 training cells, providing an interpretable capacity baseline."
    },
    {
      "name": "atac",
      "architecture": "linear",
      "hidden_dim": 0,
      "reason": "A linear projection matches RNA encoder capacity and tests whether the reduced accessibility representation admits a simple shared mapping."
    }
  ],
  "fusion": {
    "method": "mean",
    "reason": "Averaging equally sized aligned embeddings produces a compact 32-dimensional joint representation and gives both modalities equal nominal weight; it can dilute modality-specific structure."
  },
  "latent_dim": 32,
  "training": {
    "epochs": 35,
    "batch_size": 128,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "patience": 7,
    "temperature": 0.15,
    "reconstruction_weight": 1.0,
    "alignment_weight": 1.0,
    "supervised_weight": 0.0
  }
}
```

## contrastive_mlp (contrastive_reconstruction)

Symmetric paired InfoNCE encourages correspondence between RNA and ATAC, while reconstruction retains input information relevant to prediction. Modest nonlinear encoders can represent relationships missed by the linear baseline. In-batch negatives may repel biologically similar cells, so this candidate must earn selection on the fixed validation prediction score rather than its contrastive or reconstruction loss.

```json
{
  "id": "contrastive_mlp",
  "method": "contrastive_reconstruction",
  "reason": "Symmetric paired InfoNCE encourages correspondence between RNA and ATAC, while reconstruction retains input information relevant to prediction. Modest nonlinear encoders can represent relationships missed by the linear baseline. In-batch negatives may repel biologically similar cells, so this candidate must earn selection on the fixed validation prediction score rather than its contrastive or reconstruction loss.",
  "preprocessing": [
    {
      "name": "rna",
      "method": "library_log1p",
      "features": 1500,
      "components": 64,
      "standardize": true,
      "ngram": 1,
      "reason": "Use the same training-fitted library-log, variance selection, SVD, and scaling configuration as the baseline to focus the comparison on objective and encoder capacity. More unreduced genes would preserve additional detail at greater computational and overfitting cost."
    },
    {
      "name": "atac",
      "method": "tfidf_counts",
      "features": 2000,
      "components": 64,
      "standardize": true,
      "ngram": 1,
      "reason": "Use the same compact training-fitted count TF-IDF representation as the baseline. Binary TF-IDF is a plausible alternative for reducing count-depth sensitivity, but is not added here to keep the two-workflow comparison focused."
    }
  ],
  "encoders": [
    {
      "name": "rna",
      "architecture": "mlp",
      "hidden_dim": 128,
      "reason": "A 128-unit hidden layer adds moderate nonlinear capacity without a large CPU or parameter burden."
    },
    {
      "name": "atac",
      "architecture": "mlp",
      "hidden_dim": 128,
      "reason": "Matching RNA hidden width permits nonlinear cross-modal relationships while limiting capacity for this sample size."
    }
  ],
  "fusion": {
    "method": "mean",
    "reason": "Mean fusion yields 32 joint features and emphasizes shared structure. Concatenation would preserve more view-specific information but double the joint feature width and weaken comparability with the compact baseline."
  },
  "latent_dim": 32,
  "training": {
    "epochs": 35,
    "batch_size": 128,
    "learning_rate": 0.001,
    "weight_decay": 0.001,
    "patience": 7,
    "temperature": 0.2,
    "reconstruction_weight": 1.0,
    "alignment_weight": 0.0,
    "supervised_weight": 0.0
  }
}
```

Planning is a proposal, not evidence of quality. Test observations are not used for selection.
