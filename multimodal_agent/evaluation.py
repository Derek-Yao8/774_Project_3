"""Downstream held-out analysis after candidate selection."""
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,normalized_mutual_info_score,adjusted_rand_score,silhouette_score
from sklearn.cluster import KMeans
from .evaluation_metrics import predict_metrics,retrieval,joint_representation

def downstream(z,train_idx,val_idx,test_idx,xs,labels,seed,fusion='mean'):
    joint=joint_representation(z,fusion); tr=joint[train_idx]; va=joint[val_idx]; te=joint[test_idx]
    # K is a validation decision; test silhouette is descriptive, not biological validation.
    possibilities=[]
    for k in [2,3,4,5,6,8]:
        if k>=min(len(tr),len(va)): continue
        model=KMeans(n_clusters=k,n_init=10,random_state=seed).fit(tr); vl=model.predict(va)
        if 1<len(np.unique(vl))<len(vl): possibilities.append((float(silhouette_score(va,vl)),k,model))
    if not possibilities: raise ValueError('No nondegenerate validation clustering')
    _,k,model=max(possibilities,key=lambda t:t[0]); assignments=model.predict(joint)
    test_c=assignments[test_idx]
    silhouette=float(silhouette_score(te,test_c)) if 1<len(np.unique(test_c))<len(test_c) else None
    out={'clustering':{'k':k,'selection':'Maximum validation silhouette over k=2,3,4,5,6,8',
          'test_silhouette':silhouette,'test_cluster_counts':{str(c):int(sum(test_c==c)) for c in np.unique(test_c)},
          'interpretation':'Exploratory embedding geometry; clusters are not validated cell types or diagnoses.'},
         'cross_modal_prediction':predict_metrics([v[train_idx] for v in z],[v[test_idx] for v in z],
                                                  [v[train_idx] for v in xs],[v[test_idx] for v in xs])}
    if labels is not None:
        clf=LogisticRegression(C=1,max_iter=1000).fit(tr,labels[train_idx]); pred=clf.predict(te)
        out['classification']={'balanced_accuracy':float(balanced_accuracy_score(labels[test_idx],pred))}
        out['clustering'].update(ari=float(adjusted_rand_score(labels[test_idx],test_c)),nmi=float(normalized_mutual_info_score(labels[test_idx],test_c)))
    return joint,assignments,out
