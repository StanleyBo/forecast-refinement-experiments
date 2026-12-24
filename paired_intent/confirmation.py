"""Confirm information access and compare a planning rule with matched action readers."""
import json
from pathlib import Path
import numpy as np
from paired_intent import blocks, conditional, maskvalues
from experiment import flags, MASKS, prices, model

OUT = Path(__file__).resolve().parent
P = .9

def reading(d, masks, cue):
    chosen = flags[masks, :, None]
    return np.column_stack([d['x'], flags[masks],
        (chosen * d['a'][:,cue]).reshape(len(masks), -1),
        (chosen * (d['a'][:,cue] - d['b'])).reshape(len(masks), -1)])

def distinguish(d, masks):
    unequal = np.any(d['a'][:,0] != d['a'][:,1], axis=-1)
    return np.any(unequal & flags[masks], axis=-1)

def decision_costs(clear):
    return prices(clear)

def fit(tr, te):
    n = len(te['x'])
    index = np.arange(n)
    x = tr['x']
    nominal = model(71).fit(x, tr['r'].mean(1))
    val = maskvalues(tr, P)
    joint = model(71).fit(x, val[:,[0]] - val)
    singles = np.flatnonzero(flags.sum(1) == 1)
    single = model(71).fit(x, val[:,[0]] - val[:,singles])
    def base(d):
        return d['base_clearance'].reshape(-1,3,3).min(-1)
    aux = model(71).fit(x, (tr['aux_clearance'] - tr['base_clearance'][:,None]).reshape(len(x),-1))
    truth = model(71).fit(x, (tr['ref_clearance'] - base(tr)[:,None]).reshape(len(x),-1))
    def plugin(d):
        m = len(d['x'])
        b = d['base_clearance']
        a = b[:,None] + aux.predict(d['x']).reshape(m,2,9)
        y = base(d)[:,None] + truth.predict(d['x']).reshape(m,2,3)
        c = decision_costs(np.maximum(0,y))
        edited = np.where(flags[None,None],a[:,:,None],b[:,None,None])
        actions = prices(np.maximum(0,edited.reshape(m,2,len(flags),3,3).min(-1))).argmin(-1)
        expected = P*c+(1-P)*c[:,::-1]
        masks = np.take_along_axis(expected,actions,axis=2).mean(1).argmin(1)
        return masks, c.mean(1).argmin(1)
    train_plug, _ = plugin(tr)
    test_plug, prior_action = plugin(te)
    pairs = np.flatnonzero(flags.sum(1)==2)
    ident = np.any(tr['a'][:,0]!=tr['a'][:,1],axis=-1)
    fixed = max(pairs, key=lambda m:np.any(ident & flags[m],axis=1).sum())
    def reader(a,b):
        features = np.concatenate([reading(tr,a,t) for t in range(2)])
        targets = np.concatenate([conditional(tr,P)[:,t] for t in range(2)])
        predictor = model(71).fit(features,targets)
        actions = np.stack([predictor.predict(reading(te,b,t)).argmin(1) for t in range(2)],axis=1)
        return np.take_along_axis(conditional(te,P), actions[:,:,None],axis=2)[:,:,0].mean(1)
    fm_tr = np.full(len(x),fixed)
    fm_te = np.full(n,fixed)
    rv = maskvalues(te,P)
    nominal_r = te['r'].mean(1)
    bound = nominal_r.min(1)
    full = conditional(te,P).min(2).mean(1)
    order = np.argsort(-single.predict(te['x']),kind='stable',axis=1)[:,:2]
    hmask = np.searchsorted(MASKS,(1<<order).sum(1))
    test_joint = joint.predict(te['x']).argmax(1)
    informative = distinguish(te,fm_te)
    results = dict(plugin=rv[index,test_plug], joint=rv[index,test_joint], H=rv[index,hmask],
        Direct=nominal_r[index,nominal.predict(te['x']).argmin(1)],
        model_Direct=nominal_r[index,prior_action], no_query_bound=bound, signal_bound=full,
        fixed_read_bound=np.where(informative,full,bound), fixed_read_Direct=reader(fm_tr,fm_te),
        same_read_Direct=reader(train_plug,test_plug), optimal_planner_mask=rv.min(1),
        fixed_mask_informative=informative, plugin_queries=flags[test_plug].sum(1),
        fixed_planner=rv[:,val.mean(0).argmin()])
    assert np.allclose(te['r'],prices(te['ref_clearance'])-prices(te['ref_clearance']).min(2,keepdims=True))
    assert (full <= bound+1e-8).all() and (rv.min(1) <= results['plugin']+1e-8).all()
    return results, int(MASKS[fixed])

def interval(delta, seed):
    rng=np.random.default_rng(seed)
    nf, n=delta.shape
    samples=[]
    for _ in range(100):
        w=rng.multinomial(nf,np.full(nf,1/nf),size=100)/nf
        a=np.einsum('bf,fs->bs',w,delta,optimize=False)
        samples.extend(np.take_along_axis(a,rng.integers(n,size=a.shape),axis=1).mean(1))
    return [delta.mean(), *np.quantile(samples,[.05/12,1-.05/12])]

def main():
    for phase,ts,es in [('C',7711000,7712000),('D',7721000,7722000)]:
        test=blocks(es,40)
        rows=[fit(blocks(ts+6*i,6),test) for i in range(8)]
        raw={k:np.stack([r[k] for r,_ in rows]) for k in rows[0][0]}
        np.savez_compressed(OUT/f'confirm_{phase}.npz',**raw)
        pairs=[('plugin','no_query_bound'),('joint','Direct'),('plugin','same_read_Direct'),
               ('plugin','fixed_read_Direct'),('fixed_read_Direct','no_query_bound'),('H','Direct')]
        report=dict(means={k:float(v.mean()) for k,v in raw.items()},
                    fixed_masks=[m for _,m in rows], contrasts={
                        f'{a} minus {b}':interval(raw[a]-raw[b],31214) for a,b in pairs})
        (OUT/f'confirm_{phase}.json').write_text(json.dumps(report,indent=2))
        print(phase, report, flush=True)

if __name__=='__main__':main()
