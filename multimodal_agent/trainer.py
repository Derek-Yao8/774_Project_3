"""CPU candidate training; accepts train and validation arrays only."""
import copy
import numpy as np
import torch
from torch.nn import functional as F
from .models import DualEncoder
from .evaluation_metrics import selection_score

def encode(model,xs):
    model.eval()
    with torch.no_grad(): return [v.numpy() for v in model([torch.tensor(x) for x in xs])]

def train_candidate(method,train_x,val_x,task,seed,train_y=None,val_y=None,epochs=35):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    model = DualEncoder([x.shape[1] for x in train_x], 0 if train_y is None else len(np.unique(train_y)))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    tensors = [torch.tensor(x) for x in train_x]
    best, best_score, stale, history = None,-float('inf'),0,[]
    for epoch in range(epochs):
        model.train(); losses=[]; perm = rng.permutation(len(train_x[0]))
        for start in range(0,len(perm),128):
            indices=perm[start:start+128]
            if len(indices)<2: continue
            batch=[x[indices] for x in tensors]; z=model(batch)
            logits=z[0]@z[1].T/.15; target=torch.arange(len(indices))
            contrastive=(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))/2
            reconstruction=sum(F.mse_loss(dec(v),x) for dec,v,x in zip(model.decoders,z,batch))/2
            alignment=F.mse_loss(z[0],z[1])
            if method=='contrastive': loss=contrastive
            elif method=='aligned_autoencoder': loss=reconstruction+5*alignment
            elif method=='contrastive_reconstruction': loss=contrastive+.5*reconstruction
            elif method=='supervised_contrastive':
                loss=contrastive+F.cross_entropy(model.classifier((z[0]+z[1])/2),torch.tensor(train_y[indices]))
            else: raise ValueError(method)
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); optimizer.step()
            losses.append(float(loss.detach()))
        tz,vz=encode(model,train_x),encode(model,val_x)
        score=selection_score(task,tz,vz,train_x,val_x,train_y,val_y)
        history.append({'epoch':epoch+1,'training_loss':float(np.mean(losses)),'validation_score':score})
        if score>best_score+1e-6:
            best_score=score;best=copy.deepcopy(model.state_dict()); stale=0
        else: stale+=1
        if stale>=7: break
    model.load_state_dict(best)
    return model,{'method':method,'best_validation_score':best_score,'best_epoch':max(history,key=lambda h:h['validation_score'])['epoch'],
                  'epochs_run':len(history),'seed':seed,'history':history}


def planned_loss(model,batch,config,labels=None):
    """Only method-relevant terms contribute; return components for an audit trail."""
    z=model(batch);settings=config['training'];method=config['method']
    zero=z[0].new_zeros(())
    contrastive=reconstruction=alignment=supervised=zero
    if method!='aligned_autoencoder':
        logits=z[0]@z[1].T/settings['temperature'];target=torch.arange(len(z[0]))
        contrastive=(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))/2
    if settings['reconstruction_weight']:
        reconstruction=sum(F.mse_loss(dec(v),x) for dec,v,x in zip(model.decoders,z,batch))/2
    if settings['alignment_weight']:alignment=F.mse_loss(z[0],z[1])
    if settings['supervised_weight']:
        if labels is None:raise ValueError('Supervised objective requires training labels')
        supervised=F.cross_entropy(model.classifier(model.fuse(z)),labels)
    loss=(contrastive+settings['reconstruction_weight']*reconstruction+
          settings['alignment_weight']*alignment+settings['supervised_weight']*supervised)
    return loss,{'contrastive':float(contrastive.detach()),'reconstruction':float(reconstruction.detach()),
                 'alignment':float(alignment.detach()),'supervised':float(supervised.detach())}


def encode_batched(model,xs,batch_size=128):
    model.eval();parts=[[],[]]
    with torch.no_grad():
        for start in range(0,len(xs[0]),batch_size):
            result=model([torch.as_tensor(x[start:start+batch_size],dtype=torch.float32) for x in xs])
            for dest,z in zip(parts,result):dest.append(z.numpy())
    return [np.concatenate(p,axis=0) for p in parts]


def train_planned(config,train_x,val_x,task,seed,*,train_y=None,val_y=None,reference_train,reference_val):
    """All model/optimizer/loss settings come from the validated candidate configuration."""
    from .models import PlannedDualEncoder
    torch.manual_seed(seed);rng=np.random.default_rng(seed);settings=config['training']
    classes=0 if train_y is None else len(np.unique(train_y))
    model=PlannedDualEncoder([x.shape[1] for x in train_x],config,classes)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    tensors=[torch.as_tensor(x,dtype=torch.float32) for x in train_x]
    best=None;best_score=-float('inf');best_epoch=None;stale=0;history=[]
    for epoch in range(settings['epochs']):
        model.train();permutation=rng.permutation(len(train_x[0]));losses=[];terms=[];batch_sizes=[]
        for start in range(0,len(permutation),settings['batch_size']):
            indices=permutation[start:start+settings['batch_size']]
            if len(indices)<2:continue
            batch=[x[indices] for x in tensors]
            y=None if train_y is None else torch.as_tensor(train_y[indices],dtype=torch.long)
            loss,components=planned_loss(model,batch,config,y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            losses.append(float(loss.detach()));terms.append(components);batch_sizes.append(len(indices))
        if not losses:raise ValueError('No usable training batches')
        tz,vz=encode_batched(model,train_x),encode_batched(model,val_x)
        score=selection_score(task,tz,vz,reference_train,reference_val,train_y,val_y,config['fusion']['method'])
        if not np.isfinite(score):raise ValueError('Nonfinite validation score')
        history.append({'epoch':epoch+1,'training_loss':float(np.mean(losses)),'validation_score':score,
                        'loss_components':{k:float(np.mean([t[k] for t in terms])) for k in terms[0]},
                        'optimizer_steps':len(losses),'batch_sizes':batch_sizes})
        if score>best_score+1e-6:
            best_score=score;best=copy.deepcopy(model.state_dict());best_epoch=epoch+1;stale=0
        else:stale+=1
        if stale>=settings['patience']:break
    if best is None:raise ValueError('No finite checkpoint was selected')
    model.load_state_dict(best)
    return model,{'candidate_id':config['id'],'method':config['method'],'configuration':copy.deepcopy(config),
                  'best_validation_score':best_score,'best_epoch':best_epoch,'epochs_run':len(history),'seed':seed,
                  'history':history,'optimizer':{'name':'AdamW','learning_rate':optimizer.param_groups[0]['lr'],
                                               'weight_decay':optimizer.param_groups[0]['weight_decay']},
                  'fusion':config['fusion']['method'],'input_dims':[x.shape[1] for x in train_x],
                  'parameter_count':sum(p.numel() for p in model.parameters()),
                  'test_accessed':False,'selection_targets':'frozen shared reference features'}
