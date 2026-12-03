"""Export 64 prespecified four-qubit overlap circuits using the frozen quantum model."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit,qpy
from kernel import encode
from prepare import XCOL

def circuit(x,layers):
    q=QuantumCircuit(4)
    for _ in range(layers):
        for i,a in enumerate(x):
            q.h(i); q.rz(float(a),i)
        for i in range(3):
            q.rzz(float(x[i]*x[i+1]/np.pi),i,i+1)
    return q

def main():
    dest=Path(sys.argv[1]); dest.mkdir(parents=True,exist_ok=False)
    model=joblib.load('fit/quantum.joblib')['model']
    feature=pd.read_csv('data/external_features.tsv',sep='\t')
    ang=model.named_steps['scale'].transform(feature[XCOL].to_numpy())
    ker=model.named_steps['kernel']; rng=np.random.default_rng(205)
    idx=rng.choice(len(ang),64,replace=False)
    circuits=[]; audit=[]
    for m,i in enumerate(idx):
        j=m%len(ker.land_)
        x=ang[i]; z=x if m<4 else ker.land_[j]
        q=circuit(x,ker.layers).compose(circuit(z,ker.layers).inverse())
        q.measure_all(); circuits.append(q)
        k=float(abs(np.vdot(encode(z,ker.layers),encode(x,ker.layers)))**2)
        audit.append(dict(index=m,row_id=feature.row_id.iloc[i],landmark=-1 if m<4 else j,ideal=k))
    with (dest/'overlaps.qpy').open('wb') as f: qpy.dump(circuits,f)
    pd.DataFrame(audit).to_csv(dest/'overlap_keys.tsv',sep='\t',index=False)
if __name__=='__main__': main()
