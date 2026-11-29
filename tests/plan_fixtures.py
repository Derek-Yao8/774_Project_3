"""Small explicit proposals for contract and execution tests; never biomedical evidence."""
from copy import deepcopy
import json


def candidate(profile,identifier='linear_pair',method='contrastive',epochs=2):
    preprocessing=[];encoders=[]
    for view in profile['modalities']:
        kind=view['kind'];features=0;components=0
        if kind=='text':pre_method='tfidf';features=32
        elif kind=='rna':pre_method='library_log1p';features=min(6,view['features'])
        elif kind=='atac':pre_method='tfidf_counts';features=min(6,view['features'])
        elif kind=='image':pre_method='image_pixels'
        else:pre_method='numeric'
        preprocessing.append({'name':view['name'],'method':pre_method,'features':features,'components':components,
                              'standardize':kind not in ['text','image'],'ngram':1,'reason':'Small training-only feature representation'})
        encoders.append({'name':view['name'],'architecture':'linear','hidden_dim':0,'reason':'Low-capacity paired projection'})
    return {'id':identifier,'method':method,'reason':'Test paired alignment with a small CPU model',
            'preprocessing':preprocessing,'encoders':encoders,'fusion':{'method':'mean','reason':'Common aligned latent space'},
            'latent_dim':8,'training':{'epochs':epochs,'batch_size':8,'learning_rate':.003,'weight_decay':.002,
            'patience':epochs,'temperature':.2 if method!='aligned_autoencoder' else .15,
            'reconstruction_weight':.7 if method in ['aligned_autoencoder','contrastive_reconstruction'] else 0,
            'alignment_weight':2 if method=='aligned_autoencoder' else 0,
            'supervised_weight':1.2 if method=='supervised_contrastive' else 0}}


def proposal(profile,candidates=None):
    return {'schema_version':'2.0','task':profile['task'],'reason':'Explicit CPU configuration for the requested paired task',
            'candidates':deepcopy(candidates if candidates is not None else [candidate(profile)])}


def response(plan):
    return {'status':'ready','explanation':'Use the supplied compatible workflow','plan_json':json.dumps(plan),'questions':[]}
