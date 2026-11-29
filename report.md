# BIOS 774 Project 3 Report: Multimodal Representation Learning Agent

## 1. System overview and architecture

This project implements an agent that selects, executes, evaluates, and revises multimodal representation learning for biomedical data. Given a multimodal dataset and a user objective, the agent produces embeddings for each modality, a joint representation, downstream analyses, and an explanation of its decisions. The implementation focuses on automating decision-making and execution using a local CPU.

The architecture separates scientific planning from numerical execution. A ChatGPT-authenticated Codex CLI planner receives a training-data profile and a description of the implemented tools. It then proposes modality-specific preprocessing, encoders, fusion to combine the representations, latent dimension, training objective, and hyperparameters. Python checks the proposed configurations and executes it with PyTorch and scikit-learn. After initial training, the planner reviews validation evidence and either stops or proposes one changed candidate. Finally, the pipeline selects the best validation checkpoint and evaluates the winner on held-out observations.

| Stage | Main responsibility |
| --- | --- |
| Inspection | Python validates paired inputs and builds a training-data profile. |
| Planning | Codex selects preprocessing, encoders, fusion, objectives, and settings. Python checks compatibility. |
| Execution | CPU training saves fitted preprocessing, checkpoints, and validation histories. |
| Review and revision | Codex reviews validation evidence and can propose one changed candidate. |
| Evaluation and reporting | Python selects by validation and computes test metrics; AI interprets frozen results for reports. |

## Input inspection and preprocessing

The dataset configuration file identifies exactly two paired modalities and provides their paths and the analysis objective. Supported modality kinds are images, text, RNA counts, ATAC counts, and numeric tables. Inspection validates sample pairing and summarizes training observations, feature dimensions, label availability, and nonconstant features. Supplied groups and exact duplicate content are kept together during splitting.

The planner selects preprocessing appropriate to each modality, including image dimensionality reduction, text feature extraction, and normalization of RNA and ATAC measurements. It also chooses feature counts, compression settings, and scaling when appropriate. Preprocessing parameters are learned from the training data and reused for validation and test data. All images are automatically oriented using their metadata, converted to grayscale, and resized to 32 × 32 pixels before the selected preprocessing is applied.

## Tools and execution

The primary package puts inspection, planning, preprocessing, execution, training, evaluation, and reporting into separate categories. The planner adapter, strict response-validation conventions, command-line layout, and execution records were adapted from Projects 1 and 2. Project 3 has paired encoders, multimodal losses, fusion, and evaluation tools. Python, PyTorch, NumPy, SciPy, scikit-learn, Pillow, h5py, Matplotlib, and ReportLab are used for the workflow. Codex is used for planning and final result interpretation. The exact reproducibility of the underlying model version is limited because the adapter does not have a model identifier.

## 2. How the agent makes modeling decisions

The planner receives the user objective, a training-data profile, the available modeling options, and CPU resource limits. It uses modality types, sample and feature counts, nonconstant features, and label availability to propose one or two candidate workflows. Each proposal includes explanations for the preprocessing, encoders, fusion, and overall strategy.

The user objective guides what the representation should preserve. For image-caption retrieval, paired contrastive learning directly rewards identifying matching observations. For RNA/ATAC prediction, reconstruction and alignment offer a way to preserve information within each modality while learning their shared structure. Explicit labels make a classification loss available. The profile and CPU limits also inform feature reduction, encoder capacity, embedding size, and training settings.

Python independently checks whether the proposed choices can execute. It rejects incompatible encoders and preprocessing, invalid dimensions, and supervised objectives without suitable labels. Invalid responses are allowed one correction attempt, and validation performance later determines which trained candidate is retained.

## Available strategies and training settings

The agent supports four training approaches. Contrastive learning encourages matching observations from different modalities to have more similar embeddings than mismatched observations. For image–text data, this follows a CLIP-style approach, using separate image and text encoders with a symmetric contrastive loss. In the ROCOv2 experiment, these encoders are trained from scratch. A second approach combines contrastive learning with reconstruction, allowing embeddings to preserve the input features. An aligned autoencoder combines reconstruction with similarity between embeddings from the same sample. The contrastive and reconstruction-based approaches are self-supervised because they use paired observations or input features as training signals without requiring class labels. When class labels are available, a supervised approach combines contrastive learning with classification.

The planner selects linear, two-layer MLP, or compatible image CNN encoders. It chooses the embedding dimension and normalized mean or concatenated fusion, along with batch size, learning rate, weight decay, loss weights, temperature where applicable, epoch ceiling, and early-stopping patience. Both experiments train small models from scratch on CPU.

## 3. Decisions after validation

After training, the planner receives initial configurations, candidate outcomes, training-loss histories, and validation scores. It then decides whether to stop or test one changed configuration. A new revision is required to change an executable setting and meet the same compatibility and resource limits.

Initial and revised candidates share the split, seed, reference targets, and scoring criterion. A revision replaces the original winner only when its score is strictly higher, a tie or failed revised training means the original is kept. After selecting the final model using the validation results, they are then evaluated on the test data. Test scores are not used to choose or revise the model.

## 4. Evaluation protocol

For matching observations across modalities (retrieval), models are compared by how often the correct match ranks first on the validation data, averaged across both retrieval directions. Classification uses balanced accuracy. Prediction and clustering objectives use negative cross-modal normalized mean squared error so higher selection scores indicate better performance. Ridge regressors predict the other modality's reference features from training embeddings. Error is normalized against a training-mean predictor evaluated on the same observations.

All candidates use shared, train-fitted reference targets which allow for comparable prediction scores across preprocessing choices. Reconstruction training losses from different feature spaces do not select the winner. After model selection, the dataset undergoes retrieval, cross-modal prediction, and k-means clustering using the learned representations. The number of clusters is selected by comparing cluster separation on validation data. Separation is then evaluated on test data, while identifying the clusters as biological groups requires additional evidence.

After evaluation, a reporting-only AI review interprets saved metrics, controls, candidate comparisons, and limitations, with checked evidence references. It cannot change models or scores. This review was added to the saved experiments without retraining. Untrained encoders and shuffled pairs provide retrieval controls. Saved outputs include embeddings, cluster assignments, metrics, fitted preprocessors, checkpoints, and reports.

## 5. Experimental design and results

The two live experiments used public paired biomedical data, seed 42, CPU execution, and a maximum of 35 epochs per candidate. ROCOv2 used the first 600 source-training image-caption pairs from the recorded public mirror revision, split into 360 training, 120 validation, and 120 test pairs. This is an internal subset evaluation. PBMC used a seeded subset of 1,800 cells from the 11,909-cell 10x granulocyte-sorted Multiome matrix, split into 1,080 training, 360 validation, and 360 test cells.

## ROCOv2 image-caption retrieval

For this dataset, the user objective was to learn representations that retrieve the correct caption for an image and the correct image for a caption. The planner proposed a CNN/linear contrastive model and an SVD/linear contrastive alternative. The selected CNN operated on decoded image pixels. Captions used unigram TF-IDF with a maximum vocabulary of 1,000 features and a linear encoder. Both encoders produced 32-dimensional embeddings, with mean fusion for joint analyses. Training used a batch size of 64, learning rate 0.001, temperature 0.15, weight decay 0.001, and patience 7.

The CNN achieved validation recall at one of 0.07083, compared with 0.05417 for the SVD alternative. The planner observed falling training loss without further validation improvement and proposed a controlled tenfold increase in weight decay. The revised candidate also scored 0.07083. The pipeline therefore kept the original CNN checkpoint.

On the test gallery of 120 pairs, mean bidirectional recall at one was 0.08333, compared with chance 0.00833, untrained-encoder recall 0.01667, and shuffled-pair recall 0.01250. Recall at five was 0.25833 for image-to-caption and 0.25000 for caption-to-image retrieval. The model identified correct image–caption pairs more often than chance, although the correct match ranked first in only 8.33% of cases. Cross-modal normalized prediction error was 0.9978, a small difference from the mean-predictor baseline. This secondary metric provides little evidence of substantial prediction improvement.

## PBMC shared RNA/ATAC representations

For this dataset, the user objective was to discover shared structure between RNA and ATAC measurements and predict one modality from the other without cell-type labels. The planner compared a linear aligned autoencoder with an MLP contrastive-reconstruction model. The linear aligned autoencoder was selected because it achieved lower cross-modal prediction error on the validation data. The winner used library normalization and log transformation for RNA, count-based TF-IDF for ATAC, training-variable feature budgets of 1,500 genes and 2,000 peaks, and 64 SVD components per modality with standardization. Separate linear encoders produced 32-dimensional embeddings with mean fusion. Training used batch size 128, learning rate 0.001, weight decay 0.0001, reconstruction and alignment weights of one, and patience 7.

Validation normalized prediction error was 0.86870 for the aligned autoencoder and 0.87506 for the contrastive-reconstruction model. The planner proposed weaker alignment to test whether preserving modality-specific information would improve prediction. The revision worsened validation error to 0.90559, so the original model was kept. Since the models differed in both architecture and training objective, we cannot determine which difference explains the better performance.

Test normalized prediction error was 0.86628, approximately 13.4 percent below the training-mean baseline in reference feature space. Mean bidirectional retrieval recall at one was 0.02500, compared with chance 0.00278. Validation selected two clusters, with test silhouette 0.40347. One important note is that these clusters are exploratory, their relation to cell types or other biological states was not established.

## 6. Agent behavior and strengths

The experiments demonstrate that the agent can adapt its modeling choices to different modalities and user objectives within the supported methods. Its revisions were treated as hypotheses to evaluate, and neither was adopted because neither improved validation performance. This illustrates the separation between AI-proposed changes and evidence-based model selection.

The system's strengths are end-to-end automation, explicit decision authority, independently validated plans, training-only preprocessing, common comparison targets, bounded revision, and saved evidence connecting decisions and execution. A single command can run the pipeline after environment setup, data preparation, and Codex authentication. The two-dataset runner creates the named reports automatically. The system saves data splits, preprocessing settings, planner decisions, training histories, model checkpoints, and evaluation results to support reproducibility. The same workflow supports different datasets through a configuration file specifying the modalities, data locations, and user objective.

## 7. Limitations and interpretation

There are still some limitations to this project. The method catalog is intentionally restricted to small CPU encoders and four objective combinations. The agent also requires exactly two complete paired modalities. Missing-view learning, foundation-model fine-tuning, and unrestricted architecture generation are unsupported. Modality types are declared in the data configuration file, and image decoding follows fixed settings. Downstream scoring rules are programmed rather than chosen by the planner.

Experiments use small subsets, one split, and one seed. The split protocol had already been examined during earlier development, so the reported scores should be interpreted as exploratory evaluation of the current agent. Independent cohorts and repeated seeds would strengthen generalization evidence. Missing patient or study grouping can leave related observations across partitions despite exact-duplicate controls.

Cross-modal prediction is evaluated using compressed features derived from the original data. Also, improved prediction supports shared measurable information between modalities but does not establish biological mechanisms. Silhouette measures geometric separation and cannot by itself validate cell types. No clinical validity or statistical significance is claimed. The ROCOv2 retrieval performance also leaves substantial room for improvement.


## References:

1. Rückert, J., Bloch, L., Brüngel, R., Idrissi-Yaghir, A., Schäfer, H., Schmidt, C. S., Koitka, S., Pelka, O., Ben Abacha, A., Seco de Herrera, A. G., Müller, H., Horn, P. A., Nensa, F., & Friedrich, C. M. (2024). ROCOv2: Radiology Objects in COntext Version 2, an updated multimodal image dataset. Scientific Data, 11, Article 688. https://doi.org/10.1038/s41597-024-03496-6

2. 10x Genomics. (2020). PBMC from a healthy donor—granulocytes removed through cell sorting (10k) (Cell Ranger ARC 1.0.0) [Data set]. https://www.10xgenomics.com/datasets/pbmc-from-a-healthy-donor-granulocytes-removed-through-cell-sorting-10-k-1-standard-1-0-0