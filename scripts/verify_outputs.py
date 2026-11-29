"""Validate delivered artifacts against saved models and held-out metrics."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from multimodal_agent.models import from_checkpoint
from multimodal_agent.trainer import encode
from multimodal_agent.evaluation_metrics import retrieval

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path)
    args=parser.parse_args(argv)
    base=args.results_root or (ROOT/'submission/results' if (ROOT/'submission/results/roco/results.json').is_file() else ROOT/'outputs')
    torch.set_num_threads(2);checks=[]
    for i in [1,2]:
        named=base/(['roco','pbmc'][i-1])
        out=named if named.is_dir() else base/f'dataset_{i}'
        result=json.loads((out/'results.json').read_text())
        checkpoint=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
        model=from_checkpoint(checkpoint)
        with np.load(out/'transformed_features.npz') as features,np.load(out/'representations.npz') as r:
            z=encode(model,[features['a'],features['b']])
            for actual,key in zip(z,['modality_a','modality_b']):np.testing.assert_allclose(actual,r[key],atol=1e-6)
            assert len(set(r['ids']))==len(r['ids'])
            test=r['split']=='test';measured=retrieval(z[0][test],z[1][test])
            np.testing.assert_allclose(measured['mean_recall_at_1'],result['retrieval']['mean_recall_at_1'])
            expected_width=checkpoint.get('latent_dim',24)*(2 if checkpoint.get('configuration',{}).get('fusion',{}).get('method')=='concat' else 1)
            assert np.isfinite(r['joint']).all() and r['joint'].shape[1]==expected_width
        for file in ['clustering.csv','retrieval.csv','experiments.json','preprocessors.pkl','generated_report.pdf']:
            assert (out/file).is_file(),file
        checks.append({'dataset':i,'checkpoint_reproduces_embeddings':True,'retrieval_metrics_match':True})
    report_root=base if args.results_root and (base/'report.pdf').exists() else ROOT
    pages=len(PdfReader(report_root/'report.pdf').pages);assert pages<=4
    record={'checks':checks,'submission_report_pages':pages}
    (report_root/'verification.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
if __name__=='__main__':main()
