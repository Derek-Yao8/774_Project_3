from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from multimodal_agent.profile import profile_dataset
from multimodal_agent.planning import infer_task,inspect_and_plan,validate_response,make_plan
from plan_fixtures import candidate,proposal,response


class PlanningTests(unittest.TestCase):
    def test_objective_intent_inference(self):
        for objective,task in [('retrieve images','retrieval'),('classify cells','classification'),
                               ('predict ATAC','prediction'),('discover structure','clustering')]:
            self.assertEqual(infer_task(objective),task)

    def test_explicit_policy_baseline_changes_with_objective(self):
        raw=[np.ones((50,5)),np.ones((50,6))]
        cfg={'objective':'discover','task':'clustering','modalities':[{'name':n,'kind':'tabular'} for n in ['a','b']]}
        a=inspect_and_plan(cfg,raw,None,np.arange(30));cfg['task']='classification'
        b=inspect_and_plan(cfg,raw,np.arange(50)%2,np.arange(30))
        self.assertNotEqual(a['candidates'],b['candidates']);self.assertIn('supervised_contrastive',b['candidates'])


class PlanningContractTests(unittest.TestCase):
    def profile(self):
        rng=np.random.default_rng(1)
        return profile_dataset({'name':'test','objective':'retrieve paired views','task':'retrieval',
            'modalities':[{'name':'a','kind':'tabular'},{'name':'b','kind':'tabular'}]},
            [rng.normal(size=(50,5)),rng.normal(size=(50,6))],None,np.arange(30),include_compute=False)

    def test_expanded_settings_survive_validation_without_replacement(self):
        p=self.profile();c=candidate(p);c['encoders'][1].update(architecture='mlp',hidden_dim=48)
        c['preprocessing'][0].update(components=3);c['fusion']['method']='concat';c['latent_dim']=12
        original=proposal(p,[c]);validated=validate_response(response(original),p,5)
        self.assertEqual(validated['candidates'],original['candidates'])
        self.assertEqual(validated['schema_version'],'2.0')

    def test_incompatible_and_unsafe_choices_are_rejected(self):
        p=self.profile();changes=[
            lambda c:c.update(id='../escape'),lambda c:c.update(method='unsupported'),
            lambda c:c.update(method='supervised_contrastive'),lambda c:c.update(latent_dim=True),
            lambda c:c['training'].update(epochs=100),lambda c:c['training'].update(learning_rate=float('nan')),
            lambda c:c['training'].update(patience=3),lambda c:c['training'].update(reconstruction_weight=1),
            lambda c:c['encoders'][0].update(architecture='cnn',hidden_dim=32),
            lambda c:c['encoders'][0].update(hidden_dim=32),
            lambda c:c['preprocessing'][0].update(method='library_log1p'),
            lambda c:c['preprocessing'][0].update(components=5),
            lambda c:c['preprocessing'][0].update(standardize='yes'),
            lambda c:c['preprocessing'][0].update(name='wrong_view'),
            lambda c:c.update(unimplemented_option=True)]
        for i,change in enumerate(changes):
            with self.subTest(case=i):
                c=candidate(p);change(c)
                with self.assertRaises(ValueError):validate_response(response(proposal(p,[c])),p,5)
        bad=proposal(p);bad['task']='classification'
        with self.assertRaises(ValueError):validate_response(response(bad),p,5)
        c=candidate(p)
        with self.assertRaisesRegex(ValueError,'Duplicate'):validate_response(response(proposal(p,[c,c])),p,5)

    def test_same_method_with_different_named_configs_is_allowed(self):
        p=self.profile();a=candidate(p,'linear');b=candidate(p,'nonlinear')
        b['encoders'][0].update(architecture='mlp',hidden_dim=32)
        self.assertEqual(len(validate_response(response(proposal(p,[a,b])),p,5)['candidates']),2)

    def test_bounded_repair_and_mock_provenance(self):
        p=self.profile();invalid=proposal(p);invalid['candidates'][0]['training']['epochs']=100
        answers=[response(invalid),response(proposal(p))];prompts=[]
        class FakePlanner:
            def propose(self,prompt,directory):prompts.append(prompt);return answers.pop(0)
        with tempfile.TemporaryDirectory() as td:
            result=make_plan(p,Path(td)/'planning',planner=FakePlanner(),max_epochs=5)
            self.assertEqual(result['planner_execution'],'injected')
            self.assertEqual(result['planner_backend'],'injected_planner')
            self.assertEqual(len(prompts),2)
            self.assertIn('epoch budget exceeded',prompts[1])
            self.assertNotIn('[[1.0',prompts[0])
            self.assertTrue((Path(td)/'planning/attempt_1/validation_error.json').is_file())
            self.assertTrue((Path(td)/'planning/attempt_2/prompt.txt').is_file())

    def test_non_ready_or_repeated_invalid_response_never_falls_back(self):
        p=self.profile()
        class Decline:
            def propose(self,prompt,directory):
                return {'status':'not_recommended','explanation':'No suitable method','plan_json':'','questions':[]}
        class Invalid:
            calls=0
            def propose(self,prompt,directory):self.calls+=1;return {'invalid':True}
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'not_recommended'):make_plan(p,Path(td)/'decline',planner=Decline())
            backend=Invalid()
            with self.assertRaisesRegex(ValueError,'two attempts'):make_plan(p,Path(td)/'invalid',planner=backend)
            self.assertEqual(backend.calls,2)

    def test_invalid_plan_does_not_create_execution_artifacts(self):
        from multimodal_agent.execution import run_planned_candidates
        p=self.profile();plan=validate_response(response(proposal(p)),p,5)
        plan['candidates'][0]['encoders'][0]['architecture']='cnn'
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'execution'
            with self.assertRaises(ValueError):
                run_planned_candidates(plan,p,[],[],seed=42,reference_train=[],reference_val=[],out=out)
            self.assertFalse(out.exists())
