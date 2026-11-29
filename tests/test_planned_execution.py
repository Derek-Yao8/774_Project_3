from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
import torch
from torch import nn

from multimodal_agent.profile import profile_dataset
from multimodal_agent.preprocessing import PlannedPreprocessor
from multimodal_agent.models import PlannedDualEncoder,ImageCNN,from_checkpoint
from multimodal_agent.planning import validate_response,PLAN_FIELDS
from multimodal_agent.trainer import train_planned,planned_loss,encode_batched
from multimodal_agent.execution import run_planned_candidates
from plan_fixtures import candidate,proposal,response


def profile(kinds=('tabular','tabular'),task='retrieval'):
    rng=np.random.default_rng(6)
    raw=[rng.normal(size=(80,1024 if k=='image' else 12)).astype('float32') for k in kinds]
    labels=np.arange(80)%2 if task=='classification' else None
    cfg={'name':'Synthetic contract test','objective':task,'task':task,
         'modalities':[{'name':n,'kind':k} for n,k in zip(['a','b'],kinds)]}
    return profile_dataset(cfg,raw,labels,np.arange(48),include_compute=False),raw,labels


class PreprocessingExecutionTests(unittest.TestCase):
    def test_selected_normalization_reduction_and_scaling_execute(self):
        rng=np.random.default_rng(8);x=sparse.csr_matrix(rng.poisson(3,(40,10)).astype('float32'))
        spec={'name':'rna','method':'library_log1p','features':6,'components':0,'standardize':False,'ngram':1,'reason':'test'}
        library=PlannedPreprocessor('rna',spec);a=library.fit_transform(x)
        logonly=PlannedPreprocessor('rna',dict(spec,method='log1p_counts'));b=logonly.fit_transform(x)
        self.assertEqual(a.shape,(40,6));self.assertFalse(np.allclose(a,b))
        reduced=PlannedPreprocessor('rna',dict(spec,components=3,standardize=True));z=reduced.fit_transform(x)
        self.assertEqual(z.shape,(40,3));np.testing.assert_allclose(z.mean(0),0,atol=1e-5)
        features=reduced.features.copy();means=reduced.scaler.mean_.copy();reduced.transform(x*100)
        np.testing.assert_array_equal(features,reduced.features);np.testing.assert_array_equal(means,reduced.scaler.mean_)

    def test_text_ngram_vocabulary_and_atac_binarization_are_real_choices(self):
        texts=['heart lung normal','heart lung clear','abdomen liver normal','kidney lesion present']*8
        spec={'name':'text','method':'tfidf','features':100,'components':0,'standardize':False,'ngram':1,'reason':'test'}
        unigram=PlannedPreprocessor('text',spec);unigram.fit_transform(texts)
        bigram=PlannedPreprocessor('text',dict(spec,ngram=2));bigram.fit_transform(texts)
        self.assertNotIn('heart lung',unigram.vectorizer.vocabulary_);self.assertIn('heart lung',bigram.vectorizer.vocabulary_)
        before=bigram.vectorizer.vocabulary_.copy();bigram.transform(['unseenword heart'])
        self.assertEqual(before,bigram.vectorizer.vocabulary_)
        x=sparse.csr_matrix(np.random.default_rng(2).poisson(2,(40,10)).astype('float32'))
        spec=dict(spec,name='atac',method='tfidf_counts',features=5)
        counts=PlannedPreprocessor('atac',spec);binary=PlannedPreprocessor('atac',dict(spec,method='tfidf_binary'))
        self.assertFalse(np.allclose(counts.fit_transform(x),binary.fit_transform(x)))

    def test_infeasible_fitted_vocabulary_fails_without_silent_dimension_change(self):
        spec={'name':'text','method':'tfidf_svd','features':20,'components':8,'standardize':False,'ngram':1,'reason':'test'}
        with self.assertRaisesRegex(ValueError,'rank limit'):
            PlannedPreprocessor('text',spec).fit_transform(['heart lung']*20)


class PlannedTrainingTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def test_encoder_fusion_optimizer_and_checkpoint_follow_configuration(self):
        p,raw,labels=profile(task='classification');c=candidate(p,method='supervised_contrastive')
        c['encoders'][1].update(architecture='mlp',hidden_dim=40)
        c['fusion']['method']='concat';c['latent_dim']=6
        c['training'].update(learning_rate=.006,weight_decay=.03,batch_size=7)
        train=[x[:48] for x in raw];val=[x[48:64] for x in raw]
        model,record=train_planned(c,train,val,'classification',5,train_y=labels[:48],val_y=labels[48:64],
                                  reference_train=train,reference_val=val)
        self.assertIsInstance(model.encoders[0],nn.Linear)
        self.assertEqual(model.encoders[1][0].out_features,40)
        self.assertEqual(model.classifier.in_features,12)
        self.assertEqual(record['optimizer']['learning_rate'],.006)
        self.assertEqual(record['optimizer']['weight_decay'],.03)
        self.assertEqual(record['epochs_run'],2)
        self.assertEqual(record['history'][0]['batch_sizes'],[7,7,7,7,7,7,6])
        expected=encode_batched(model,val)
        saved={'state_dict':model.state_dict(),'configuration':c,'input_dims':[12,12],'classes':2}
        actual=encode_batched(from_checkpoint(saved),val)
        for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)

    def test_cnn_and_image_preprocessing_are_connected(self):
        p,raw,_=profile(kinds=('image','tabular'));c=candidate(p)
        c['encoders'][0].update(architecture='cnn',hidden_dim=24)
        validate_response(response(proposal(p,[c])),p,2)
        processors=[PlannedPreprocessor(v['kind'],spec) for v,spec in zip(p['modalities'],c['preprocessing'])]
        x=[pp.fit_transform(r[:20]) for pp,r in zip(processors,raw)]
        model=PlannedDualEncoder([v.shape[1] for v in x],c)
        self.assertIsInstance(model.encoders[0],ImageCNN)
        out=model([torch.tensor(v) for v in x]);self.assertEqual(out[0].shape,(20,8))
        loss,_=planned_loss(model,[torch.tensor(v) for v in x],c);loss.backward()
        self.assertIsNotNone(model.encoders[0].network[0].weight.grad)

    def test_temperature_and_loss_weights_change_actual_loss(self):
        p,raw,_=profile();c=candidate(p,method='contrastive_reconstruction')
        torch.manual_seed(4);model=PlannedDualEncoder([12,12],c);batch=[torch.tensor(x[:8]) for x in raw]
        base,terms=planned_loss(model,batch,c)
        changed=deepcopy(c);changed['training']['reconstruction_weight']=2.7
        weighted,_=planned_loss(model,batch,changed)
        self.assertAlmostEqual(float((weighted-base).detach()),2*terms['reconstruction'],places=5)
        changed=deepcopy(c);changed['training']['temperature']=.8
        other,_=planned_loss(model,batch,changed)
        self.assertNotAlmostEqual(float(base.detach()),float(other.detach()),places=5)

    def test_candidates_share_reference_targets_and_never_receive_test_arrays(self):
        p,raw,_=profile(task='prediction');a=candidate(p,'full');b=candidate(p,'reduced')
        for spec in b['preprocessing']:spec['components']=4
        plan=validate_response(response(proposal(p,[a,b])),p,2)
        train=[x[:48] for x in raw];val=[x[48:64] for x in raw]
        rt=[np.zeros((48,3),dtype='float32') for _ in raw];rv=[np.ones((16,3),dtype='float32') for _ in raw]
        calls=[]
        def fake(config,tx,vx,task,seed,**kwargs):
            calls.append((config['id'],[v.shape[1] for v in tx],kwargs['reference_train'],kwargs['reference_val']))
            model=PlannedDualEncoder([v.shape[1] for v in tx],config)
            return model,{'method':config['method'],'best_validation_score':float(len(calls)),
                          'best_epoch':1,'history':[],'input_dims':[v.shape[1] for v in tx]}
        with tempfile.TemporaryDirectory() as td,patch('multimodal_agent.trainer.train_planned',side_effect=fake):
            winner,score,records=run_planned_candidates(plan,p,train,val,seed=3,reference_train=rt,reference_val=rv,out=Path(td)/'execution')
            self.assertEqual(winner['configuration']['id'],'reduced')
        self.assertEqual(calls[0][1],[12,12]);self.assertEqual(calls[1][1],[4,4])
        for item in calls:self.assertIs(item[2],rt);self.assertIs(item[3],rv)


class StoppingAndObjectiveTests(unittest.TestCase):
    def test_patience_stops_on_validation_scores(self):
        torch.set_num_threads(2)
        p,raw,_=profile();c=candidate(p,epochs=6);c['training']['patience']=2
        train=[x[:48] for x in raw];val=[x[48:64] for x in raw]
        with patch('multimodal_agent.trainer.selection_score',return_value=.5):
            model,record=train_planned(c,train,val,'retrieval',5,reference_train=train,reference_val=val)
        self.assertEqual(record['epochs_run'],3);self.assertEqual(record['best_epoch'],1)

    def test_aligned_autoencoder_uses_its_selected_weights_without_contrastive_loss(self):
        p,raw,_=profile();c=candidate(p,method='aligned_autoencoder')
        model=PlannedDualEncoder([12,12],c);batch=[torch.tensor(x[:8]) for x in raw]
        loss,parts=planned_loss(model,batch,c)
        self.assertEqual(parts['contrastive'],0)
        self.assertAlmostEqual(float(loss.detach()),.7*parts['reconstruction']+2*parts['alignment'],places=5)
