"""Human-readable downstream results with sample IDs."""
import csv
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize

def export_tables(output):
    output=Path(output)
    with np.load(output/'representations.npz',allow_pickle=False) as r:
        with (output/'clustering.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['sample_id','split','cluster'])
            writer.writerows(zip(r['ids'],r['split'],r['clusters']))
        test=np.flatnonzero(r['split']=='test');a=normalize(r['modality_a'][test]);b=normalize(r['modality_b'][test]);ids=r['ids'][test]
        sim=a@b.T
        with (output/'retrieval.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['direction','query_id','rank','retrieved_id','cosine_similarity','paired_match'])
            for direction,scores in [('a_to_b',sim),('b_to_a',sim.T)]:
                for i,row in enumerate(scores):
                    for rank,j in enumerate(np.argsort(-row,kind='stable')[:5],1):
                        writer.writerow([direction,ids[i],rank,ids[j],float(row[j]),int(i==j)])
