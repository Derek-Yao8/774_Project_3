import json
import tempfile
import unittest
from pathlib import Path
from multimodal_agent.interpretation import interpret_results, validate


class InterpretationTests(unittest.TestCase):
    def fixture(self, out):
        for name, value in [('results.json', {'objective': 'match', 'score': .2}),
                            ('experiments.json', []), ('plan.json', {}), ('preprocessing.json', [])]:
            (out/name).write_text(json.dumps(value))

    def response(self):
        return {'findings': [{'topic': topic, 'text': 'A cautious interpretation grounded in the saved objective.',
                             'evidence': ['/results/objective']}
                            for topic in ['objective', 'comparison', 'downstream', 'limitations']]}

    def test_reporting_cannot_modify_frozen_artifacts(self):
        response = self.response()
        class Reviewer:
            backend = 'test'
            def interpret(self, prompt, folder, schema): return response
        with tempfile.TemporaryDirectory() as td:
            out = Path(td); self.fixture(out)
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            result = interpret_results(out, Reviewer())
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['execution'], 'injected')
            self.assertEqual(before, {name: (out/name).read_bytes() for name in before})
            self.assertTrue((out/'interpretation/evidence.json').exists())

    def test_invalid_evidence_repaired_once(self):
        good = self.response()
        class Reviewer:
            calls = 0
            def interpret(self, prompt, folder, schema):
                self.calls += 1
                bad = json.loads(json.dumps(good))
                bad['findings'][0]['evidence'] = ['/results/invented']
                return bad if self.calls == 1 else good
        with tempfile.TemporaryDirectory() as td:
            out = Path(td); self.fixture(out); reviewer = Reviewer()
            self.assertEqual(interpret_results(out, reviewer)['status'], 'completed')
            self.assertEqual(reviewer.calls, 2)

    def test_failure_is_explicit_and_keeps_results(self):
        class Reviewer:
            def interpret(self, *args): raise RuntimeError('offline')
        with tempfile.TemporaryDirectory() as td:
            out = Path(td); self.fixture(out)
            original = (out/'results.json').read_bytes()
            result = interpret_results(out, Reviewer())
            self.assertEqual(result['status'], 'unavailable')
            self.assertEqual(result['error'], 'offline')
            self.assertEqual(original, (out/'results.json').read_bytes())

    def test_rejects_model_change_fields(self):
        response = self.response(); response['selected_candidate'] = 'replacement'
        with self.assertRaises(ValueError): validate(response, {'results': {'objective': 'match'}})
