# 10x PBMC Multiome CPU subset

## Objective and data

Discover joint RNA/ATAC structure and predict paired modalities without cell-type labels

Source: https://cf.10xgenomics.com/samples/cell-arc/1.0.0/pbmc_granulocyte_sorted_10k/pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5

## Agent decisions

Discover joint RNA/ATAC structure without labels while supporting paired-modality prediction. Compare two compact workflows within CPU limits. Fit feature selection, normalization statistics, SVD, and scaling on training only. Select checkpoints and the winning candidate using negative cross-modal normalized MSE on the fixed reference targets; candidate reconstruction losses are not comparable selection scores. Evaluate the final test split once. No biological clustering accuracy or prediction performance is assumed.

Validation decision (revise): One controlled revision is justified. The linear aligned autoencoder achieved the better validation score (-0.868705 versus -0.875060) and peaked at epoch 28. Both candidates later worsened while training loss decreased, so longer training is unsupported. Test weaker alignment in the stronger baseline to assess whether retaining more modality-specific information improves prediction. The existing comparison confounds encoder and objective changes and does not establish why the baseline won.

The selected workflow used rna linear encoder, atac linear encoder and mean fusion with 32 dimensions per view. It trained with aligned_autoencoder, a batch size of 128, and learning rate 0.001. A compact linear baseline combines reconstruction with explicit paired embedding alignment. This suits shared continuous variation and cross-modal prediction without requiring each cell to be distinguishable from every other cell. Reconstruction discourages collapsed embeddings, though excessive alignment can suppress modality-specific biology. A nonlinear contrastive alternative is included for comparison.

Encoders were trained from scratch on the local CPU.

## Preprocessing

rna: library_log1p, producing 64 features. Library normalization followed by log1p reduces sequencing-depth and count-scale effects. Select 1500 features by training variance, then fit 64-component SVD and training-only scaling to provide compact, balanced encoder inputs. SVD can discard weak biological signals but reduces CPU cost and noise.

atac: tfidf_counts, producing 64 features. Count TF-IDF reduces the influence of ubiquitous peaks while preserving count information. Select 2000 training-variable peaks and fit 64-component SVD plus training-only scaling. This is CPU-efficient but may retain depth-related variation and omit rare accessibility programs; no unsupported component-removal step is assumed.

## Validation experiments

aligned_linear (aligned_autoencoder): best validation score -0.8687, epoch 28

contrastive_mlp (contrastive_reconstruction): best validation score -0.8751, epoch 5

aligned_linear_weaker_alignment (aligned_autoencoder): best validation score -0.9056, epoch 4

## Held-out quantitative and downstream findings

Selected: aligned_autoencoder. Samples: {'source': 11909, 'used': 1800, 'train': 1080, 'validation': 360, 'test': 360}. Validation selection score: -0.8687 (negative validation mean cross-modal normalized MSE on frozen reference targets).

Held-out paired retrieval: mean R@1 0.0250; random-ranking expectation 0.0028; gallery 360. A-to-B R@5 0.1556, B-to-A R@5 0.1167.

Cross-modal prediction: mean normalized MSE 0.8663 (below 1 beats a training-mean predictor; targets are train-fitted, standardized SVD features). Clustering: k=2, test silhouette=0.4035. Untrained encoder R@1 0.0056; shuffled-pair R@1 0.0069.

## Interpretation

The selected encoder improves paired retrieval over the untrained control on this split. No statistical significance is claimed from a single small test set. Cross-modal prediction improves on the training-mean baseline in reduced feature space. Embedding separation and silhouette alone cannot establish biological validity.

## Limitations

One validation review with at most one revised candidate.

Single split/seed; no statistical or clinical validity is established.

Small CPU encoders trained from scratch; no pretrained foundation model.

Exact duplicate content and supplied groups are split together; absent patient/study groups remain a limitation.

Cross-modal prediction concerns fixed reduced reference features, not raw measurements.

Complete paired inputs and exactly two modalities are required.

## Joint embedding

![Embedding](outputs/live_submission/pbmc/embedding.png)

## Reproducibility

The source hashes, dependency versions, immutable split IDs, candidate histories, preprocessing objects, model checkpoint, and per-sample embeddings are saved beside this report. Only load trusted pickle/checkpoint files.