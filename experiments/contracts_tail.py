from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from g3 import prepare,feature,PAIRS,EGO,costs,fit

P=Path(__file__).resolve().parent
Q=P/'diagnostic_inputs'
def objective():
    out={}
    with np.load(Q/'REACHABLE_ACTIONS.npz') as arc,np.load(Q/'TEST_RAW.npz') as raw:
        assert np.array_equal(arc['root_ids'],raw['root_ids'])
        for k in ['threshold','exposure','conservative']:
            cost=arc[k+'_true_cost'];acts=arc[k+'_pair_actions']
            assert acts.shape==(2400,36)
            v=cost.min(1)[:,None]-np.take_along_axis(cost,acts,1)
            np.testing.assert_allclose(v,arc[k+'_pair_values'],atol=1e-12,rtol=0)
            best=v.max(1);direct=raw[k+'_adapted_Direct_V']
            delta=direct-best
            rng=np.random.default_rng(8771525)
            draws=np.concatenate([delta[rng.integers(len(delta),size=(100,len(delta)))].mean(1) for _ in range(200)])
            out[k]=dict(h=-raw[k+'_adapted_H_V'].mean(),oracle=-best.mean(),direct=-direct.mean(),
                        advantage=delta.mean(),interval=np.quantile(draws,[.025/3,1-.025/3]).tolist())
    return out

def tail():
    te=prepare('TEST')
    with np.load(P/'g3_roots.npz') as z:
        assert np.array_equal(z['ids'],te['ids'])
        diff=z['fixed_reader_loss']-z['direct_loss']
        sel=np.flatnonzero(diff>50)
        with np.load(Q/'tail_trajectories.npz') as rows:
            assert np.array_equal(rows['ids'],z['ids'][sel])
            distances=np.linalg.norm(EGO[None].astype(float)-rows['xy'].astype(float),axis=-1)
        clear=distances.min(2)
        np.testing.assert_allclose(costs(clear),te['truth'][sel],rtol=0,atol=1e-7)
        ix=np.arange(len(sel));a=z['direct'][sel];b=z['fixed_reader'][sel]
        costs_diff=costs(clear[ix,b])-costs(clear[ix,a]);np.testing.assert_allclose(costs_diff,diff[sel],atol=1e-7)
        rep=np.argsort(diff[sel],kind='stable')[(len(sel)-1)//2]
        records=[dict(id=str(z['ids'][j]),direct=int(a[t]),reader=int(b[t]),distances=clear[t].tolist(),
                      difference=diff[j]) for t,j in enumerate(sel)]
        fig,ax=plt.subplots(figsize=(3.35,1.72))
        for act,col,style,label in [(a[rep],'#236a72','-','Unqueried Direct'),(b[rep],'#a34128','--','Fixed-read Direct')]:
            ax.plot(np.arange(56)*.1,distances[rep,act],color=col,ls=style,lw=1.35,label=label)
        ax.axhline(3,color='#424242',lw=.7,ls=':');ax.set(xlabel='Time (s)',ylabel='Separation (m)',xlim=(0,5.5))
        ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)
        ax.legend(fontsize=6.8,frameon=False,loc='upper right')
        fig.tight_layout(pad=.38);fig.savefig(P.parent/'figures'/'tail_case.pdf');plt.close(fig)
        return dict(total=diff.sum(),tail=diff[sel].sum(),other=diff.sum()-diff[sel].sum(),
            crossings=int(((clear[ix,a]>=3)&(clear[ix,b]<3)).sum()),example=records[rep],cases=records)

def readers():
    tr,te=[prepare(s) for s in ['TRAIN','TEST']]
    h=fit(tr['x'],tr['h'])
    order=np.argsort(-h.predict(tr['x']),axis=1,kind='stable')[:,:2]
    rng=np.random.default_rng(42111)
    pairs=[PAIRS[rng.integers(len(PAIRS),size=len(tr['x']))] for _ in range(8)]+[order]
    pair=json.loads((P/'g3_results.json').read_text())['fixed_reader']
    testpair=np.broadcast_to(pair,(len(te['r']),2))
    out={}; idx=np.arange(len(te['r']))
    for name in ['aux','base']:
        train=tr if name=='aux' else dict(tr,a=tr['b'])
        test=te if name=='aux' else dict(te,a=te['b'])
        x=np.concatenate([feature(train,m) for m in pairs]);y=np.tile(tr['r'],(len(pairs),1))
        observed=feature(test,testpair)
        losses=[]
        for seed in [42111,42112,42113]:
            head=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=5,random_state=seed,n_jobs=4).fit(x,y)
            losses.append(te['r'][idx,head.predict(observed).argmin(1)])
        out[name]=np.stack(losses)
    np.savez_compressed(P/'matched_reader_roots.npz',ids=te['ids'],**out)
    with np.load(P/'g3_roots.npz') as z:np.testing.assert_allclose(out['aux'][0],z['fixed_reader_loss'])
    delta=(out['aux']-out['base']).mean(0);rng=np.random.default_rng(42118)
    boot=np.concatenate([delta[rng.integers(len(idx),size=(100,len(idx)))].mean(1) for _ in range(200)])
    return dict(pair=pair,means={n:v.mean(1).tolist() for n,v in out.items()},delta=delta.mean(),interval=np.quantile(boot,[.025,.975]).tolist())

if __name__=='__main__':
    import sys
    for name,fn in [('objectives',objective),('tail',tail),('readers',readers)]:
        if len(sys.argv)>1 and name not in sys.argv[1:]:continue
        result=fn()
        (P/(name+'_final.json')).write_text(json.dumps(result,indent=2))
        print(name,result,flush=True)
