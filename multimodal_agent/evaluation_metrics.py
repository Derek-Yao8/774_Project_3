"""Quantitative tools; no model training or planner calls."""
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import balanced_accuracy_score

def retrieval(a,b):
    sim = normalize(a)@normalize(b).T
    out = {}
    for name,s in [('a_to_b',sim),('b_to_a',sim.T)]:
        order = np.argsort(-s,axis=1,kind='stable'); ranks = np.argmax(order==np.arange(len(s))[:,None],axis=1)+1
        out[name] = {'recall_at_1':float(np.mean(ranks<=1)), 'recall_at_5':float(np.mean(ranks<=min(5,len(s)))),
                     'median_rank':float(np.median(ranks))}
    out['mean_recall_at_1'] = (out['a_to_b']['recall_at_1']+out['b_to_a']['recall_at_1'])/2
    out['gallery_size'] = len(a); out['chance_recall_at_1'] = 1/len(a)
    return out

def predict_metrics(train_z,eval_z,train_x,eval_x):
    scores = {}
    for source,target in [(0,1),(1,0)]:
        model = Ridge(alpha=10).fit(train_z[source],train_x[target])
        pred = model.predict(eval_z[source])
        if pred.ndim == 1 and eval_x[target].ndim == 2:
            pred = pred[:, None]
        mse = np.mean((pred-eval_x[target])**2)
        null = np.mean((train_x[target].mean(0)-eval_x[target])**2)
        scores[f'{source}_to_{target}'] = {'normalized_mse':float(mse/max(null,1e-8)), 'mse':float(mse),
                                          'train_mean_predictor_mse':float(null)}
    scores['mean_normalized_mse'] = float(np.mean([scores[k]['normalized_mse'] for k in ('0_to_1','1_to_0')]))
    return scores

def joint_representation(views,fusion='mean'):
    if fusion=='mean':return normalize((views[0]+views[1])/2)
    if fusion=='concat':return normalize(np.concatenate(views,axis=1))
    raise ValueError('Unsupported fusion')

def selection_score(task, tz,vz,tx,vx,ty=None,vy=None,fusion='mean'):
    if task=='retrieval': return retrieval(*vz)['mean_recall_at_1']
    if task=='classification':
        clf = LogisticRegression(C=1,max_iter=1000).fit(joint_representation(tz,fusion),ty)
        return float(balanced_accuracy_score(vy,clf.predict(joint_representation(vz,fusion))))
    return -predict_metrics(tz,vz,tx,vx)['mean_normalized_mse']

