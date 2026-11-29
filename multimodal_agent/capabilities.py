"""Versioned scientific tool contracts; narrative cannot override executable behavior."""
TASKS = ['retrieval','clustering','classification','prediction']
METHODS = {
 'contrastive': {'objective':'Symmetric paired InfoNCE with in-batch negatives','requires_labels':False},
 'contrastive_reconstruction': {'objective':'Paired InfoNCE plus feature reconstruction MSE','requires_labels':False},
 'aligned_autoencoder': {'objective':'Feature reconstruction MSE plus paired embedding MSE','requires_labels':False},
 'supervised_contrastive': {'objective':'Paired InfoNCE plus joint-label cross entropy','requires_labels':True},
}
PREPROCESSING = {
 'image': ['image_pixels','image_svd'],
 'text': ['tfidf','tfidf_svd'],
 'rna': ['library_log1p','log1p_counts'],
 'atac': ['tfidf_counts','tfidf_binary'],
 'tabular': ['numeric'],
}
ENCODERS = {
 'linear':'One trainable linear projection to joint latent space.',
 'mlp':'Linear -> ReLU -> Linear, with planner-selected hidden width.',
 'cnn':'Image pixels only: two convolutions (16,32 channels), ReLU, adaptive pooling 4x4, hidden projection, latent projection.',
}
COMMON = {'version':'2.0','device':'cpu','max_candidates':2,'execution_rounds':2,
          'preprocessing_fit':'train','test_data_for_selection':False,
          'image_decode':'EXIF correction, 32x32 grayscale pixels in [0,1]; acquisition contract, not a learned transform.',
          'feature_selection':'RNA/ATAC: largest nonzero training variances; feature count chosen by planner.',
          'text':'Training vocabulary only; TF-IDF max features and unigram/bigram range chosen by planner.',
          'reconstruction_domain':'The candidate input features; loss is not directly comparable across preprocessors.',
          'selection_domain':'Frozen reference targets for cross-modal prediction; never candidate-specific target spaces.',
          'resource_limits':'Per-candidate epoch, batch, dimension and feature ceilings; no hard wall-clock or RSS limit in this stage.',
          'missing_modalities':'Not implemented; require complete paired observations.'}
