import json,tempfile,unittest
from pathlib import Path
import numpy as np
from multimodal_agent.data import load_manifest,split_indices
from multimodal_agent.preprocessing import Preprocessor
from multimodal_agent.planning import inspect_and_plan
from multimodal_agent.evaluation_metrics import retrieval

class EvaluationTests(unittest.TestCase):
    def test_retrieval_known_matches(self):
        z=np.eye(10);self.assertEqual(retrieval(z,z)['mean_recall_at_1'],1)
        self.assertEqual(retrieval(z,np.roll(z,1,axis=0))['mean_recall_at_1'],0)

    def test_cross_modal_metrics_match_analytic_ridge_predictions(self):
        from multimodal_agent.evaluation_metrics import predict_metrics, selection_score
        # Centered scalar training inputs make the ridge solutions analytic.
        # With alpha=10, slopes are 8/14 for A->B and 8/26 for B->A.
        train_z=[np.array([[-1.],[1.],[-1.],[1.]]),
                 np.array([[-2.],[2.],[-2.],[2.]])]
        train_x=[np.array([[2.],[4.],[2.],[4.]]),
                 np.array([[-7.],[-3.],[-7.],[-3.]])]
        eval_z=[np.array([[2.],[-3.]]),np.array([[3.],[-1.]])]
        eval_x=[np.array([[5.],[1.]]),np.array([[-2.],[-11.]])]
        measured=predict_metrics(train_z,eval_z,train_x,eval_x)
        predictions=[-5+(8/14)*eval_z[0],3+(8/26)*eval_z[1]]
        ratios=[]
        for source,target in ((0,1),(1,0)):
            mse=float(np.mean((predictions[source]-eval_x[target])**2))
            baseline=float(np.mean((train_x[target].mean(0)-eval_x[target])**2))
            record=measured[f'{source}_to_{target}']
            self.assertAlmostEqual(record['mse'],mse)
            self.assertAlmostEqual(record['train_mean_predictor_mse'],baseline)
            self.assertAlmostEqual(record['normalized_mse'],mse/baseline)
            ratios.append(mse/baseline)
        self.assertAlmostEqual(measured['mean_normalized_mse'],np.mean(ratios))
        self.assertAlmostEqual(selection_score('prediction',train_z,eval_z,train_x,eval_x),
                               -np.mean(ratios))

    def test_cross_modal_constant_targets_have_finite_zero_error(self):
        from multimodal_agent.evaluation_metrics import predict_metrics
        train=[np.arange(8.).reshape(4,2),np.arange(12.).reshape(4,3)]
        targets=[np.full((4,2),7.),np.full((4,3),-2.)]
        result=predict_metrics(train,[x[:2] for x in train],targets,[x[:2] for x in targets])
        self.assertEqual(result['mean_normalized_mse'],0.)
