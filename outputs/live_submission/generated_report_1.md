# ROCOv2 CPU subset

## Objective and data

Learn paired representations for bidirectional image-caption retrieval

Source: https://zenodo.org/records/8333645

## Agent decisions

The 360 complete image-caption pairs support label-free paired representation learning. Compare a CNN that preserves image spatial structure with a lower-capacity SVD baseline. Both use symmetric paired InfoNCE and validation bidirectional R@1 for checkpointing and candidate selection; no performance is assumed. Fit all preprocessing on training only and evaluate the final test set once. Retrieval compares individual view embeddings regardless of fusion.

Validation decision (revise): One additional candidate is justified as a controlled regularization test. The CNN achieved higher validation R@1 than the SVD baseline (0.07083 versus 0.05417), but its training loss fell from 0.902 at epoch 14 to 0.532 at epoch 21 without validation improvement. This suggests a generalization limit rather than insufficient training. Increase only CNN candidate weight decay tenfold; the small validation differences do not guarantee improvement.

The selected workflow used image cnn encoder, caption linear encoder and mean fusion with 32 dimensions per view. It trained with contrastive, a batch size of 64, and learning rate 0.001. A small CNN can learn local radiographic patterns from the supplied grayscale pixels, while a linear text encoder limits capacity on only 360 pairs. Pure InfoNCE directly targets paired retrieval without allocating capacity to reconstructing pixels or frequent caption terms. Training from scratch avoids pretrained models; limited data and low image resolution may constrain generalization.

Encoders were trained from scratch on the local CPU.

## Preprocessing

image: image_pixels, producing 1024 features. Preserve the decoded 32x32 spatial grid and [0,1] intensities required by the CNN; no fitted image transformation is needed.

caption: tfidf, producing 1000 features. Training-only unigram TF-IDF provides a sparse, modest-width caption representation. Unigrams reduce vocabulary fragmentation relative to bigrams on this small corpus. Do not silently reduce the requested width if the fitted vocabulary is insufficient.

## Validation experiments

cnn_tfidf_contrastive (contrastive): best validation score 0.0708, epoch 14

svd_linear_contrastive (contrastive): best validation score 0.0542, epoch 23

cnn_tfidf_contrastive_wd010 (contrastive): best validation score 0.0708, epoch 14

## Held-out quantitative and downstream findings

Selected: contrastive. Samples: {'source': 600, 'used': 600, 'train': 360, 'validation': 120, 'test': 120}. Validation selection score: 0.0708 (validation mean bidirectional R@1).

Held-out paired retrieval: mean R@1 0.0833; random-ranking expectation 0.0083; gallery 120. A-to-B R@5 0.2583, B-to-A R@5 0.2500.

Cross-modal prediction: mean normalized MSE 0.9978 (below 1 beats a training-mean predictor; targets are train-fitted, standardized SVD features). Clustering: k=2, test silhouette=0.1205. Untrained encoder R@1 0.0167; shuffled-pair R@1 0.0125.

## Interpretation

The objective on the ROCOv2 CPU subset was to learn paired representations that retrieve captions from images and images from captions. On the held-out test gallery of 120 pairs, recall at rank 1 was 8.33% in each direction, above random chance at 0.83% and the mean recall of the untrained and shuffled-pair controls at 1.67% and 1.25%, respectively. Absolute matching accuracy remained low. Recall at rank 5 was 25.83% for image-to-caption retrieval and 25.00% for caption-to-image retrieval.

The original CNN–TF-IDF contrastive candidate was selected with a validation mean bidirectional R@1 of 0.07083, ahead of the linear SVD baseline at 0.05417. The candidates differed in both preprocessing and encoder architecture, so the score gap cannot be attributed to either change alone. The revision increased weight decay from 0.001 to 0.01 and matched the original at 0.07083, yielding no improvement on the selection metric.

Cross-modal prediction targeted fixed, standardized SVD features fitted on the training partition. Normalized MSE was 0.9946 from image to caption and 1.0011 from caption to image, so prediction was slightly better than the training-mean baseline in one direction and slightly worse in the other. The mean of 0.9978 indicates essentially baseline-level prediction in the reduced feature space. Validation silhouette selected two clusters. Their test counts were 66 and 54, and a test silhouette of 0.121 indicates weak separation in the embedding space.

The experiment used one split and seed 42, with 360 training pairs and 120 pairs each for validation and test. Exact duplicates were kept together during splitting, but missing patient and study grouping leaves independence at those levels unverified. The reported differences are descriptive for this split, and their stability across other splits and seeds remains unknown.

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