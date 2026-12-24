"""Compare two placement rules with one unrestricted action reader."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent


def run(phase, offset):
    from paired_intent import blocks, conditional, reader_features
    from experiment import flags, model

    pairs = np.flatnonzero(flags.sum(1) == 2)
    test = blocks(offset+1000,10)
    raw = []
    for k in range(4):
        train = blocks(offset+20*k,6)
        calibration = blocks(offset+20*k+10,3)
        rng = np.random.default_rng(offset+k)
        n = len(train['x'])
        xs, ys = [], []
        for _ in range(4):
            masks = rng.choice(pairs,n)
            for cue in range(2):
                xs.append(reader_features(train,masks,cue))
                ys.append(conditional(train,.9)[:,cue])
        head = model(71).fit(np.concatenate(xs),np.concatenate(ys))
        def choose_actions(d, masks):
            return np.stack([head.predict(reader_features(d,masks,t)).argmin(1)
                             for t in range(2)],axis=1)
        def loss(d, actions):
            return np.take_along_axis(conditional(d,.9),actions[:,:,None],axis=2)[:,:,0].mean(1)
        ncal = len(calibration['x'])
        costs = np.column_stack([loss(calibration,choose_actions(calibration,np.full(ncal,m)))
                                 for m in pairs])
        fixed = pairs[costs.mean(0).argmin()]
        selector = model(71).fit(calibration['x'], costs-costs.mean(1,keepdims=True))
        adaptive = pairs[selector.predict(test['x']).argmin(1)]
        fixed_masks = np.full(len(adaptive),fixed)
        assert (flags[adaptive].sum(1)==2).all() and flags[fixed].sum()==2
        fa, aa = choose_actions(test,fixed_masks), choose_actions(test,adaptive)
        np.testing.assert_array_equal(fa[adaptive==fixed], aa[adaptive==fixed])
        raw.append(dict(fixed=loss(test,fa),adaptive=loss(test,aa),
                        fixed_masks=fixed_masks,adaptive_masks=adaptive,
                        fixed_actions=fa,adaptive_actions=aa,calibration_means=costs.mean(0)))
        print(phase,k,'fit complete',flush=True)
    data = {key:np.stack([row[key] for row in raw]) for key in raw[0]}
    np.savez_compressed(ROOT/f'open_reader_{phase}.npz',**data)
    delta=data['adaptive']-data['fixed']
    rng=np.random.default_rng(offset+2000)
    nf,n=delta.shape
    samples=[]
    for _ in range(100):
        w=rng.multinomial(nf,np.full(nf,1/nf),size=100)/nf
        vals=np.einsum('bf,fs->bs',w,delta,optimize=False)
        samples.extend(np.take_along_axis(vals,rng.integers(n,size=vals.shape),axis=1).mean(1))
    result=dict(fixed=data['fixed'].mean(),adaptive=data['adaptive'].mean(),delta=delta.mean(),
                interval=np.quantile(samples,[.0125,.9875]).tolist(),
                per_fit=delta.mean(1).tolist(),different_pair=(data['fixed_masks']!=data['adaptive_masks']).mean(),
                different_action=(data['fixed_actions']!=data['adaptive_actions']).mean())
    (ROOT/f'open_reader_{phase}.json').write_text(json.dumps(result,indent=2))
    print(phase,result,flush=True)


if __name__=='__main__':
    sys.path.insert(0, str(ROOT.parent / 'paired_intent'))
    for phase,offset in [('E',9310000),('F',9410000)]:
        if len(sys.argv)==1 or phase in sys.argv[1:]:
            run(phase,offset)
