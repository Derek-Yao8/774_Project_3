"""Training-fitted modality-specific transformations."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

class Preprocessor:
    def __init__(self, kind, seed=42): self.kind,self.seed = kind,seed
    def _base(self,x,fit):
        if self.kind == 'text':
            if fit: self.vectorizer = TfidfVectorizer(max_features=2000,ngram_range=(1,2),min_df=1,sublinear_tf=True)
            return self.vectorizer.fit_transform(x) if fit else self.vectorizer.transform(x)
        if self.kind in {'rna','atac'}:
            x = sparse.csr_matrix(x,dtype=np.float32)
            if fit:
                # Sparse variance/occupancy feature selection, fitted on training cells only.
                mean = np.asarray(x.mean(0)).ravel()
                var = np.asarray(x.power(2).mean(0)).ravel()-mean**2
                self.features = np.argsort(var)[-min(2000,x.shape[1]):]
            # Library size uses all observed features, including at transform time.
            total = np.asarray(x.sum(1)).ravel().clip(1)
            x = x[:,self.features]
            x = sparse.diags((10000 if self.kind=='rna' else 1)/total)@x
            if self.kind == 'rna': x.data = np.log1p(x.data)
            else:
                if fit: self.idf = np.log1p(x.shape[0]/(1+np.asarray((x>0).sum(0)).ravel()))
                x = x.multiply(self.idf)
            return x.tocsr()
        return np.asarray(x,dtype=np.float32)
    def fit_transform(self,x):
        z = self._base(x,True)
        components = min(64,z.shape[0]-2,z.shape[1]-1)
        if components < 2: raise ValueError('Too few informative input features')
        self.svd = TruncatedSVD(n_components=components,random_state=self.seed)
        reduced = self.svd.fit_transform(z)
        self.scaler = StandardScaler().fit(reduced)
        return self.scaler.transform(reduced).astype(np.float32)
    def transform(self,x): return self.scaler.transform(self.svd.transform(self._base(x,False))).astype(np.float32)
    def describe(self):
        steps = {'rna':'Top training-variance genes, library normalization to 10,000, log1p',
                 'atac':'Top training-variance peaks, library-normalized TF-IDF with training IDF',
                 'image':'EXIF correction, grayscale, resize 32x32, pixels / 255',
                 'text':'Training vocabulary, unigram/bigram sublinear TF-IDF, max 2000 terms',
                 'tabular':'Numeric finite matrix'}
        return steps[self.kind]+f'; training-fitted SVD ({self.svd.n_components} dimensions) and standardization'


class PlannedPreprocessor:
    """Execute a validated, explicit AI preprocessing specification."""
    def __init__(self, kind, config, seed=42):
        self.kind,self.config,self.seed=kind,dict(config),seed
        self.svd=self.scaler=None

    def _base(self, values, fit):
        method=self.config['method']
        if self.kind=='text':
            if fit:
                self.vectorizer=TfidfVectorizer(max_features=self.config['features'],
                    ngram_range=(1,self.config['ngram']),sublinear_tf=True)
            return self.vectorizer.fit_transform(values) if fit else self.vectorizer.transform(values)
        if self.kind in {'rna','atac'}:
            x=sparse.csr_matrix(values,dtype=np.float32)
            if fit:
                mean=np.asarray(x.mean(0)).ravel()
                variance=np.maximum(np.asarray(x.power(2).mean(0)).ravel()-mean**2,0)
                eligible=np.flatnonzero(variance>1e-10)
                count=self.config['features']
                if len(eligible)<count:
                    raise ValueError(f'Only {len(eligible)} nonconstant features for requested {count}; replan explicitly')
                self.features=eligible[np.argsort(variance[eligible],kind='stable')[-count:]]
            total=np.asarray(x.sum(1)).ravel().clip(1)
            selected=x[:,self.features].copy()
            if method=='library_log1p':
                selected=sparse.diags(10000/total)@selected
                selected.data=np.log1p(selected.data)
            elif method=='log1p_counts':selected.data=np.log1p(selected.data)
            elif method in {'tfidf_counts','tfidf_binary'}:
                if method=='tfidf_binary':
                    selected.data[:]=1
                    total=np.asarray((x>0).sum(1)).ravel().clip(1)
                selected=sparse.diags(1/total)@selected
                if fit:self.idf=np.log1p(selected.shape[0]/(1+np.asarray((selected>0).sum(0)).ravel()))
                selected=selected.multiply(self.idf)
            return selected.tocsr()
        return np.asarray(values,dtype=np.float32)

    def fit_transform(self,values):
        x=self._base(values,True)
        components=self.config['components']
        if components:
            if components>=min(x.shape):
                raise ValueError(f'Requested {components} SVD components exceed fitted matrix rank limit {min(x.shape)-1}')
            self.svd=TruncatedSVD(n_components=components,random_state=self.seed)
            x=self.svd.fit_transform(x)
        elif sparse.issparse(x):x=x.toarray()
        if self.config['standardize']:
            self.scaler=StandardScaler().fit(x);x=self.scaler.transform(x)
        result=np.asarray(x,dtype=np.float32)
        if not np.isfinite(result).all():raise ValueError('Nonfinite preprocessed features')
        self.output_dim=result.shape[1]
        return result

    def transform(self,values):
        x=self._base(values,False)
        if self.svd is not None:x=self.svd.transform(x)
        elif sparse.issparse(x):x=x.toarray()
        if self.scaler is not None:x=self.scaler.transform(x)
        result=np.asarray(x,dtype=np.float32)
        if not np.isfinite(result).all():raise ValueError('Nonfinite preprocessed features')
        return result

    def describe(self):
        return {'kind':self.kind,'specification':self.config,'output_dim':self.output_dim,
                'fit_on':'training partition only','selected_feature_positions':getattr(self,'features',np.array([],dtype=int)).tolist()}
