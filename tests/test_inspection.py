import json,tempfile,unittest
from pathlib import Path
import numpy as np
from multimodal_agent.data import load_manifest,split_indices
from multimodal_agent.preprocessing import Preprocessor
from multimodal_agent.planning import inspect_and_plan
from multimodal_agent.evaluation_metrics import retrieval

class InspectionTests(unittest.TestCase):
    def test_group_split_prevents_overlap(self):
        groups=np.repeat(np.arange(40),3);splits=split_indices(groups,42)
        sets=[set(groups[v]) for v in splits.values()]
        self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        self.assertEqual(len(set(np.concatenate(list(splits.values())))),120)

    def test_text_vocab_is_training_only(self):
        p=Preprocessor('text');p.fit_transform(['a heart lung','heart chest','normal lung','normal abdomen','heart normal'])
        before=p.vectorizer.vocabulary_.copy(); p.transform(['neverobservedword lung'])
        self.assertEqual(before,p.vectorizer.vocabulary_);self.assertNotIn('neverobservedword',before)

    def test_atac_idf_unchanged_on_transform(self):
        rng=np.random.default_rng(1);p=Preprocessor('atac');p.fit_transform(rng.poisson(2,(40,12)).astype('float32'))
        before=p.idf.copy();p.transform(rng.poisson(20,(10,12)).astype('float32'))
        np.testing.assert_array_equal(before,p.idf)

    def test_mismatched_pairs_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);np.savez(d/'a.npz',X=np.ones((50,8)),ids=np.arange(50));np.savez(d/'b.npz',X=np.ones((50,8)),ids=np.arange(50)[::-1])
            (d/'manifest.json').write_text(json.dumps({'name':'test','objective':'retrieve','task':'retrieval','modalities':[{'name':k,'kind':'tabular','path':k+'.npz'} for k in ['a','b']]}))
            with self.assertRaisesRegex(ValueError,'Paired IDs'):load_manifest(d/'manifest.json')

    def test_negative_counts_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);np.savez(d/'a.npz',X=-np.ones((50,8)),ids=np.arange(50))
            (d/'manifest.json').write_text(json.dumps({'objective':'retrieve','task':'retrieval','modalities':[{'name':k,'kind':'rna','path':'a.npz'} for k in ['a','b']]}))
            with self.assertRaisesRegex(ValueError,'nonnegative'):load_manifest(d/'manifest.json')
