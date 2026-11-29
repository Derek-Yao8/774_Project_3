# Multimodal representation learning plan

Backend: codex_cli_chatgpt

Objective: Learn paired representations for bidirectional image-caption retrieval

The 360 complete image-caption pairs support label-free paired representation learning. Compare a CNN that preserves image spatial structure with a lower-capacity SVD baseline. Both use symmetric paired InfoNCE and validation bidirectional R@1 for checkpointing and candidate selection; no performance is assumed. Fit all preprocessing on training only and evaluate the final test set once. Retrieval compares individual view embeddings regardless of fusion.

Selection: validation mean bidirectional R@1. Equal scores favor the earlier candidate.

## cnn_tfidf_contrastive (contrastive)

A small CNN can learn local radiographic patterns from the supplied grayscale pixels, while a linear text encoder limits capacity on only 360 pairs. Pure InfoNCE directly targets paired retrieval without allocating capacity to reconstructing pixels or frequent caption terms. Training from scratch avoids pretrained models; limited data and low image resolution may constrain generalization.

```json
{
  "id": "cnn_tfidf_contrastive",
  "method": "contrastive",
  "reason": "A small CNN can learn local radiographic patterns from the supplied grayscale pixels, while a linear text encoder limits capacity on only 360 pairs. Pure InfoNCE directly targets paired retrieval without allocating capacity to reconstructing pixels or frequent caption terms. Training from scratch avoids pretrained models; limited data and low image resolution may constrain generalization.",
  "preprocessing": [
    {
      "name": "image",
      "method": "image_pixels",
      "features": 0,
      "components": 0,
      "standardize": false,
      "ngram": 1,
      "reason": "Preserve the decoded 32x32 spatial grid and [0,1] intensities required by the CNN; no fitted image transformation is needed."
    },
    {
      "name": "caption",
      "method": "tfidf",
      "features": 1000,
      "components": 0,
      "standardize": false,
      "ngram": 1,
      "reason": "Training-only unigram TF-IDF provides a sparse, modest-width caption representation. Unigrams reduce vocabulary fragmentation relative to bigrams on this small corpus. Do not silently reduce the requested width if the fitted vocabulary is insufficient."
    }
  ],
  "encoders": [
    {
      "name": "image",
      "architecture": "cnn",
      "hidden_dim": 64,
      "reason": "The implemented two-convolution encoder supplies spatial inductive bias with a modest hidden projection for CPU training."
    },
    {
      "name": "caption",
      "architecture": "linear",
      "hidden_dim": 0,
      "reason": "A single learned projection keeps the sparse text branch low capacity; an MLP would add flexibility but increase overfitting risk."
    }
  ],
  "fusion": {
    "method": "mean",
    "reason": "Mean fusion gives a compact 32-dimensional joint representation while retrieval still compares the two separate view embeddings."
  },
  "latent_dim": 32,
  "training": {
    "epochs": 35,
    "batch_size": 64,
    "learning_rate": 0.001,
    "weight_decay": 0.001,
    "patience": 7,
    "temperature": 0.15,
    "reconstruction_weight": 0,
    "alignment_weight": 0,
    "supervised_weight": 0
  }
}
```

## svd_linear_contrastive (contrastive)

A compact linear baseline tests whether broad image variation and caption co-occurrence suffice without learning convolutions. SVD reduces optimization cost and parameter count, but may discard subtle image findings or rare clinical terms because it preserves variance rather than paired relevance. Use the same retrieval selection metric as the CNN candidate.

```json
{
  "id": "svd_linear_contrastive",
  "method": "contrastive",
  "reason": "A compact linear baseline tests whether broad image variation and caption co-occurrence suffice without learning convolutions. SVD reduces optimization cost and parameter count, but may discard subtle image findings or rare clinical terms because it preserves variance rather than paired relevance. Use the same retrieval selection metric as the CNN candidate.",
  "preprocessing": [
    {
      "name": "image",
      "method": "image_svd",
      "features": 0,
      "components": 64,
      "standardize": true,
      "ngram": 1,
      "reason": "Training-fitted rank-64 image SVD compresses 1024 pixels, with rank below both image width and 360 training samples. Standardization balances retained feature scales, although it can increase the influence of low-variance variation."
    },
    {
      "name": "caption",
      "method": "tfidf_svd",
      "features": 1000,
      "components": 64,
      "standardize": true,
      "ngram": 1,
      "reason": "Training-only unigram TF-IDF followed by rank-64 SVD gives a dense low-rank text representation; the rank is below the requested vocabulary width and sample count. Standardization balances scales. An insufficient fitted vocabulary must fail explicitly rather than resize."
    }
  ],
  "encoders": [
    {
      "name": "image",
      "architecture": "linear",
      "hidden_dim": 0,
      "reason": "A linear projection after SVD provides a low-capacity image baseline with inexpensive CPU optimization."
    },
    {
      "name": "caption",
      "architecture": "linear",
      "hidden_dim": 0,
      "reason": "A linear projection learns cross-modal alignment from compressed text features without an additional hidden layer."
    }
  ],
  "fusion": {
    "method": "mean",
    "reason": "Mean fusion retains a compact 32-dimensional joint representation consistent with aligned views; retrieval uses separate embeddings."
  },
  "latent_dim": 32,
  "training": {
    "epochs": 35,
    "batch_size": 64,
    "learning_rate": 0.001,
    "weight_decay": 0.001,
    "patience": 7,
    "temperature": 0.15,
    "reconstruction_weight": 0,
    "alignment_weight": 0,
    "supervised_weight": 0
  }
}
```

Planning is a proposal, not evidence of quality. Test observations are not used for selection.
