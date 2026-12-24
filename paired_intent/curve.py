import json
from pathlib import Path
import numpy as np
from experiment import prep, prices, flags, MASKS, model

P=Path(__file__).resolve().parent
N=(16,64,256,1800)
METHODS=('H','joint','sequential','Direct','remaining_cost_Direct','queried_Direct','fixed_edit')

def extend(d):
    updated=np.where(flags[None,:,:],d['a'][:,None,:],d['b'][:,None,:])
    cost=prices(updated.reshape(len(updated),len(flags),3,3).min(-1))
    action=cost.argmin(-1)
    d['maskloss']=np.take_along_axis(d['r'],action,axis=1)
    return d

def combine(blocks):
    return {k:np.concatenate([d[k] for d in blocks]) for k in blocks[0]}

def rules(d):
    maskloss=d['maskloss']; rows=np.arange(len(maskloss))
    # First cell chosen within this training sample using singleton planner regret.
    singles=np.flatnonzero(flags.sum(1)==1)
    first=int(np.argmax(flags[singles[maskloss[:,singles].mean(0).argmin()]]))
    second=np.flatnonzero(flags[:,first])
    fixed=maskloss.mean(0).argmin()
    def first_features(z):
        a=z['b'].copy();a[:,first]=z['a'][:,first]
        return np.column_stack([z['x'],a,prices(a.reshape(-1,3,3).min(2))])
    f=first_features(d)
    def fit(x,y):return model(71).fit(x,y)
    h=fit(d['x'],maskloss[:,[0]]-maskloss[:,singles])
    joint=fit(d['x'],maskloss[:,[0]]-maskloss)
    seq=fit(f,maskloss[:,second]-maskloss[:,second].min(1,keepdims=True))
    direct=fit(d['x'],d['r'])
    def basecost(z):return prices(z['b'].reshape(-1,3,3).min(2))
    # Relative costs use the same units/gauge for training and decision-time prior.
    def relative(z):return z-z.min(1,keepdims=True)
    residual=fit(d['x'],d['r']-relative(basecost(d)))
    def two_features(z,mask):
        present=flags[mask]
        a=z['b'].copy();a[present]=z['a'][present]
        return np.column_stack([z['x'],present,a,prices(a.reshape(-1,3,3).min(2))])
    # Train Direct on the same acquired mask features. Train and test receive no
    # scenario's reference at prediction; the read set is the sequential policy's.
    first_masks=second[seq.predict(f).argmin(1)]
    reader=fit(two_features(d,first_masks),d['r'])
    def evaluate(z):
        idx=np.arange(len(z['x']))
        masks=second[seq.predict(first_features(z)).argmin(1)]
        order=np.argsort(-h.predict(z['x']),kind='stable',axis=1)[:,:2]
        original=np.searchsorted(MASKS,(1<<order).sum(axis=1))
        return np.stack([
            z['maskloss'][idx,original],z['maskloss'][idx,joint.predict(z['x']).argmax(1)],
            z['maskloss'][idx,masks],z['r'][idx,direct.predict(z['x']).argmin(1)],
            z['r'][idx,(relative(basecost(z))+residual.predict(z['x'])).argmin(1)],
            z['r'][idx,reader.predict(two_features(z,masks)).argmin(1)],z['maskloss'][:,fixed]])
    return evaluate

def run():
    summaries={}
    for phase, train_start, test_start in [('A',6501000,6502000),('B',6511000,6512000)]:
        test=extend(combine([prep(test_start+i,450) for i in range(10)]))
        loss={n:[] for n in N}
        for j in range(12):
            train=extend(combine([prep(train_start+j*4+i,450) for i in range(4)]))
            for n in N:
                loss[n].append(rules({k:v[:n] for k,v in train.items()})(test))
        arrays={str(n):np.stack(v) for n,v in loss.items()}
        np.savez_compressed(P/f'curve_{phase}.npz',**arrays)
        table={}
        for n in N:
            v=arrays[str(n)]
            entry={'mean':dict(zip(METHODS,v.mean(axis=(0,2)))),'contrasts':{}}
            for m in (0,2):
                for b in (3,4,5):
                    delta=v[:,m,:]-v[:,b,:]
                    # Crossed bootstrap: same independently resampled fitting
                    # cohorts and common scene indices for both paired methods.
                    rng=np.random.default_rng(98031)
                    B=12000; boot=[]
                    for _ in range(B//100):
                        weights=rng.multinomial(12,np.full(12,1/12),size=100)/12
                        collapsed=np.einsum('bf,fs->bs',weights,delta,optimize=False)
                        ix=rng.integers(delta.shape[1],size=collapsed.shape)
                        boot.extend(np.take_along_axis(collapsed,ix,axis=1).mean(1))
                    entry['contrasts'][METHODS[m]+' minus '+METHODS[b]]=[delta.mean(),*np.quantile(boot,[.05/12,1-.05/12])]
            table[str(n)]=entry
        summaries[phase]=table
        (P/'curve.json').write_text(json.dumps(summaries,indent=2))
        print(phase,{n:table[str(n)]['mean'] for n in N},flush=True)

if __name__=='__main__':run()

