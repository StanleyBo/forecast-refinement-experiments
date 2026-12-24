"""Monte Carlo precision diagnostic for a nearly zero endpoint. Same data and estimator."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits

p=Path(__file__).resolve().parent
def repeat(phase):
    with np.load(p/f'confirm_{phase}.npz') as z:
        delta=z['H']-z['Direct']
    nf,n=delta.shape
    rng=np.random.default_rng(31215)
    samples=[]
    for _ in range(1000):
        w=rng.multinomial(nf,np.full(nf,1/nf),size=100)/nf
        a=w@delta
        samples.extend(np.take_along_axis(a,rng.integers(n,size=a.shape),axis=1).mean(axis=1))
    return np.quantile(samples,[.05/12,1-.05/12]).tolist()

with threadpool_limits(limits=1):
    out={phase:repeat(phase) for phase in 'CD'}
(p/'precision.json').write_text(json.dumps(out,indent=2))
print(out)
