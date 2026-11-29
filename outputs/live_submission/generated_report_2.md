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

The goal was to discover shared RNA and ATAC structure and predict each paired modality from the other without cell-type labels in the 10x PBMC Multiome CPU subset. On the held-out test set, bidirectional mean recall at rank 1 was 2.50% in a gallery of 360, above random chance (0.28%), the untrained encoder control (0.56%), and the shuffled-pair control (0.69%). The embeddings captured some paired signal, but exact matching accuracy was low: median ranks were 33 and 40 in the two directions.

The original linear aligned autoencoder, aligned_linear, won with a validation score of −0.868705 at epoch 28, ahead of the nonlinear contrastive candidate at −0.875060. The score was negative mean cross-modal normalized MSE on frozen reference targets, so a larger score meant lower prediction error. Reducing the alignment weight from 1.0 to 0.1 yielded −0.905586 and worsened validation performance relative to the original. The initial candidates differed in encoder architecture, training objective, and regularization, so their ranking cannot isolate the contribution of any one setting.

Test prediction beat the training-mean baseline in both directions on fixed, training-fitted standardized SVD features. Normalized MSE was 0.8343 for RNA to ATAC and 0.8983 for ATAC to RNA, averaging 0.8663. These errors describe prediction in the reduced feature spaces. Validation silhouette selected two clusters in the joint embedding. On test, the silhouette was 0.4035 and the clusters contained 152 and 208 cells. This separation describes exploratory embedding geometry, with no cell identities assigned.

The evaluation used one train, validation, and test split with seed 42 and included 1,800 cells. Exact duplicates were kept together during splitting. Patient and study grouping was unavailable, leaving generalization to new patients or studies unverified. The reported metrics are descriptive for this split, and the evaluation provides no basis for claims about statistical significance or clinical utility.

AI-generated interpretation of frozen results; no model selection or training changes were made.

## Limitations

One validation review with at most one revised candidate.

Single split/seed; no statistical or clinical validity is established.

Small CPU encoders trained from scratch; no pretrained foundation model.

Exact duplicate content and supplied groups are split together; absent patient/study groups remain a limitation.

Cross-modal prediction concerns fixed reduced reference features, not raw measurements.

Complete paired inputs and exactly two modalities are required.

## Joint embedding

![Embedding](embedding.png)

## Reproducibility

The source hashes, dependency versions, immutable split IDs, candidate histories, preprocessing objects, model checkpoint, and per-sample embeddings are saved beside this report. Only load trusted pickle/checkpoint files.