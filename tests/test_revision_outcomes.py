"""Controlled validation outcomes exercise real training and final artifact selection."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from multimodal_agent.pipeline import run
from multimodal_agent.trainer import train_planned
from plan_fixtures import candidate, proposal, response


class RevisingPlanner:
    backend = 'test_planner'

    def propose(self, prompt, directory):
        profile = json.loads(prompt[prompt.index('{"methods":'):])['profile']
        revised = directory.parent.name == 'review'
        config = candidate(profile, 'revised' if revised else 'initial', epochs=2)
        config['latent_dim'] = 6 if revised else 4
        return response(proposal(profile, [config]))


class RevisionOutcomeTests(unittest.TestCase):
    def check_outcome(self, revised_score, expected):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rng = np.random.default_rng(17)
            for name in ('a', 'b'):
                np.savez(root / f'{name}.npz', X=rng.normal(size=(60, 10)),
                         ids=np.arange(60))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({
                'name': 'Synthetic revision regression test',
                'objective': 'Retrieve paired observations', 'task': 'retrieval',
                'modalities': [
                    {'name': name, 'kind': 'tabular', 'path': f'{name}.npz'}
                    for name in ('a', 'b')
                ],
            }))
            output = root / 'run'

            def controlled_training(config, *args, **kwargs):
                state = json.loads((output / 'pipeline.json').read_text())
                self.assertFalse(state['test_accessed'])
                if config['id'] == 'revised' and revised_score is None:
                    raise RuntimeError('Injected revised training failure')
                score = revised_score if config['id'] == 'revised' else 0.2
                with patch('multimodal_agent.trainer.selection_score', return_value=score):
                    return train_planned(config, *args, **kwargs)

            with patch('multimodal_agent.trainer.train_planned', side_effect=controlled_training):
                result = run(manifest, output, epochs=2, planner=RevisingPlanner())

            self.assertEqual(result['selected_candidate'], expected)
            self.assertEqual(result['scientific_revision_rounds'], 1)
            self.assertEqual(result['validation_selection_score'],
                             revised_score if expected == 'revised' else 0.2)
            directory = (output / 'review' / 'execution' / 'revised'
                         if expected == 'revised' else output / 'execution' / 'initial')
            for name in ('model.pt', 'preprocessors.pkl', 'preprocessing.json'):
                self.assertEqual((output / name).read_bytes(), (directory / name).read_bytes())
            checkpoint = torch.load(output / 'model.pt', weights_only=True)
            self.assertEqual(checkpoint['configuration']['id'], expected)
            with np.load(output / 'representations.npz') as representations:
                self.assertEqual(representations['joint'].shape[1],
                                 6 if expected == 'revised' else 4)
            records = json.loads((output / 'experiments.json').read_text())
            self.assertEqual(records[1]['status'],
                             'failed' if revised_score is None else 'success')
            if revised_score is None:
                self.assertIn('Injected revised training failure', records[1]['error'])
            state = json.loads((output / 'pipeline.json').read_text())
            self.assertEqual(state['status'], 'completed')
            stages = [event['stage'] for event in state['events']]
            self.assertLess(stages.index('revision_execution'), stages.index('evaluation'))

    def test_better_revision_supplies_final_checkpoint_and_representations(self):
        self.check_outcome(0.8, 'revised')

    def test_failed_revision_preserves_original_artifacts_and_completes(self):
        self.check_outcome(None, 'initial')

    def test_tied_revision_preserves_original(self):
        self.check_outcome(0.2, 'initial')
