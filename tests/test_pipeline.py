import json,tempfile,unittest
from pathlib import Path
import numpy as np
from multimodal_agent.data import load_manifest,split_indices
from multimodal_agent.preprocessing import Preprocessor
from multimodal_agent.planning import inspect_and_plan
from multimodal_agent.evaluation_metrics import retrieval

class PipelineTests(unittest.TestCase):
    def test_supervised_end_to_end(self):
        from multimodal_agent.pipeline import run
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);rng=np.random.default_rng(4);labels=np.arange(100)%2;latent=rng.normal(size=(100,4))+labels[:,None]*2
            for k in ['a','b']:np.savez(d/(k+'.npz'),X=latent@rng.normal(size=(4,12))+.1*rng.normal(size=(100,12)),ids=np.arange(100))
            (d/'meta.json').write_text(json.dumps([{'id':str(i),'label':str(labels[i]),'group':str(i//2)} for i in range(100)]))
            cfg={'name':'Synthetic integration test (not biomedical evidence)','objective':'classify','task':'classification','metadata':'meta.json','modalities':[{'name':k,'kind':'tabular','path':k+'.npz'} for k in ['a','b']]}
            (d/'manifest.json').write_text(json.dumps(cfg));r=run(d/'manifest.json',d/'out',epochs=2,backend='policy')
            self.assertIn('classification',r['downstream']);self.assertTrue((d/'out/model.pt').exists())
            state=json.loads((d/'out/pipeline.json').read_text())
            self.assertEqual(state['status'],'completed')
            self.assertTrue(state['test_accessed'])
            for value in state['artifacts'].values():self.assertTrue((d/'out'/value).exists(),value)
            self.assertEqual((d/'out/results.json').read_bytes(),(d/'out/evaluation/results.json').read_bytes())
            with np.load(d/'out/representations.npz') as reps:self.assertEqual(reps['joint'].shape,(100,24))
            with self.assertRaises(FileExistsError):run(d/'manifest.json',d/'out',epochs=2)


class PipelineRecordTests(unittest.TestCase):
    def test_partial_existing_output_is_never_overwritten(self):
        from multimodal_agent.pipeline import run
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'out';out.mkdir();marker=out/'incomplete.txt';marker.write_text('keep')
            with self.assertRaises(FileExistsError):run(Path(td)/'absent.json',out)
            self.assertEqual(marker.read_text(),'keep')
            self.assertEqual(list(out.iterdir()),[marker])

    def test_input_failure_has_stage_and_machine_readable_record(self):
        from multimodal_agent.pipeline import run
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'out'
            with self.assertRaises(FileNotFoundError):run(Path(td)/'absent.json',out)
            state=json.loads((out/'pipeline.json').read_text())
            error=json.loads((out/'validation_error.json').read_text())
            self.assertEqual(state['status'],'failed')
            self.assertEqual(error['stage'],'inspection')
            self.assertFalse(state['test_accessed'])

    def test_legacy_preprocessor_pickle_loads(self):
        import pickle
        # This fixture is constructed with the historical module path, then unpickled through the shim.
        from multimodal_agent.preprocessing import Preprocessor
        import mmagent.data
        self.assertIs(mmagent.data.Preprocessor,Preprocessor)
        original=Preprocessor.__module__
        try:
            Preprocessor.__module__='mmagent.data'
            blob=pickle.dumps(Preprocessor('tabular'))
        finally:Preprocessor.__module__=original
        self.assertIsInstance(pickle.loads(blob),Preprocessor)


class AIConfiguredPipelineTests(unittest.TestCase):
    def test_injected_ai_plan_controls_full_pipeline_without_becoming_live_evidence(self):
        from copy import deepcopy
        from unittest.mock import patch
        import torch
        from multimodal_agent.pipeline import run
        from multimodal_agent.models import from_checkpoint
        from multimodal_agent.trainer import encode_batched
        from plan_fixtures import candidate,proposal,response
        captured=[]
        class Planner:
            backend='test_planner'
            revise=False
            def propose(self,prompt,directory):
                # Parse the compact profile supplied to the planner, not an external test configuration.
                payload=json.loads(prompt[prompt.index('{"methods":'):])
                p=payload['profile']
                if directory.parent.name=='review':
                    assert 'validation_score' in prompt and 'training_loss' in prompt
                    if self.revise:
                        revised=deepcopy(captured[0])
                        revised.update(id='revised_classifier',latent_dim=7)
                        return response(proposal(p,[revised]))
                    return dict(status='not_recommended',explanation='Keep the initial validation checkpoint.',plan_json='',questions=[])
                c=candidate(p,'planned_classifier',method='supervised_contrastive')
                for pre in c['preprocessing']:pre['components']=4
                c['encoders'][0].update(architecture='mlp',hidden_dim=32)
                c['fusion']['method']='concat';c['latent_dim']=5
                c['training'].update(learning_rate=.004,batch_size=9)
                captured.append(deepcopy(c));return response(proposal(p,[c]))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rng=np.random.default_rng(13);labels=np.arange(100)%2
            signal=rng.normal(size=(100,4))+labels[:,None]*1.5
            for name in ['a','b']:
                np.savez(root/f'{name}.npz',X=signal@rng.normal(size=(4,12))+.1*rng.normal(size=(100,12)),ids=np.arange(100))
            (root/'metadata.json').write_text(json.dumps([{'id':str(i),'label':str(labels[i])} for i in range(100)]))
            cfg={'name':'Synthetic AI wiring test','objective':'classify samples','task':'classification','metadata':'metadata.json',
                 'modalities':[{'name':name,'kind':'tabular','path':f'{name}.npz'} for name in ['a','b']]}
            (root/'manifest.json').write_text(json.dumps(cfg))
            out=root/'run';r=run(root/'manifest.json',out,epochs=2,planner=Planner())
            self.assertEqual(r['selected_configuration'],captured[0])
            self.assertEqual(r['planner_backend'],'test_planner')
            self.assertEqual(r['planner_execution'],'injected')
            self.assertEqual(r['scientific_revision_rounds'],0)
            checkpoint=torch.load(out/'model.pt',weights_only=True,map_location='cpu')
            self.assertEqual(checkpoint['configuration'],captured[0]);self.assertEqual(checkpoint['input_dims'],[4,4])
            model=from_checkpoint(checkpoint)
            with np.load(out/'transformed_features.npz') as x,np.load(out/'representations.npz') as saved:
                z=encode_batched(model,[x['a'],x['b']])
                self.assertEqual(saved['joint'].shape,(100,10))
                for actual,key in zip(z,['modality_a','modality_b']):np.testing.assert_allclose(actual,saved[key],atol=1e-6)
            state=json.loads((out/'pipeline.json').read_text());self.assertEqual(state['status'],'completed')
            self.assertTrue((out/'execution/planned_classifier/configuration.json').exists())
            history=json.loads((out/'execution/planned_classifier/history.json').read_text())
            self.assertLessEqual(len(history),2);self.assertLessEqual(max(history[0]['batch_sizes']),9)
            before=[e['stage'] for e in state['events']]
            self.assertLess(before.index('execution'),before.index('evaluation'))
            report=(out/'generated_report.md').read_text()
            self.assertIn('Injected test planner',report)
            self.assertIn('planned_classifier',report)

            reviser=Planner()
            reviser.revise=True
            revised_out=root/'revised'
            result=run(root/'manifest.json',revised_out,epochs=2,planner=reviser)
            records=json.loads((revised_out/'experiments.json').read_text())
            self.assertEqual([c['candidate_id'] for c in records], ['planned_classifier','revised_classifier'])
            self.assertEqual(result['scientific_revision_rounds'],1)
            self.assertEqual(result['selected_candidate'],max(records,key=lambda c:c['best_validation_score'])['candidate_id'])
            stages=[e['stage'] for e in json.loads((revised_out/'pipeline.json').read_text())['events']]
            self.assertLess(stages.index('revision_execution'),stages.index('evaluation'))

    def test_cli_defaults_to_ai_and_policy_is_explicit(self):
        from unittest.mock import patch
        from multimodal_agent.cli import run_main
        with patch('multimodal_agent.pipeline.run') as execute:
            self.assertEqual(run_main(['configs/roco.json','--out','unused']),0)
            self.assertEqual(execute.call_args.kwargs['backend'],'codex')
        with patch('multimodal_agent.pipeline.run') as execute:
            self.assertEqual(run_main(['configs/roco.json','--out','unused','--planner','policy']),0)
            self.assertEqual(execute.call_args.kwargs['backend'],'policy')
