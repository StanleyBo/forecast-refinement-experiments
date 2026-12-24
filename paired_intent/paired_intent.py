"""Paired information-access intervention in the junction simulator."""
import inspect
import json
from pathlib import Path
import numpy as np
import junction as j
from experiment import MASKS,flags,prices,model

P=Path(__file__).resolve().parent
def dynamics():
    src=inspect.getsource(j.simulate)
    old="yield_strength={'base':1.2,'aux':3.8,'ref':3.5}[mode]"
    assert src.count(old)==1
    src=src.replace('def simulate(state,noise,mode):','def simulate(state,noise,mode,strength):').replace(old,'yield_strength=strength')
    env=dict(vars(j));exec(src,env)
    return env['simulate']

sim=dynamics()
def data(seed,n):
    rng=np.random.default_rng(seed)
    lead=rng.uniform(-17,-5,n)
    s=np.column_stack([lead,lead-rng.uniform(4,11,n),rng.uniform(2,6,n),rng.uniform(2,6,n),rng.uniform(-1,1,n)])
    noise=rng.normal(0,.7,(n,32,j.T,2))
    zero=np.zeros((n,1,j.T,2))
    b=j.simulate(s,zero,'base')[:,0]
    a=np.stack([sim(s,zero,'aux',u)[:,0] for u in [1.5,6.1]],axis=1)
    ref=np.stack([sim(s,noise,'ref',u).mean(1) for u in [1.2,5.8]],axis=1)
    truth=np.stack([j.cost(ref[:,t]) for t in range(2)],axis=1)
    r=truth-truth.min(2,keepdims=True)
    east=-12+j.SCHEDULES[:,None]*j.DT*np.arange(1,j.T+1)
    dist=lambda v:np.sqrt(east[...,None]**2+v**2)
    d=dist(b)
    x=np.column_stack([s,b[:,:,3::4].reshape(n,-1),np.diff(b[:,:,3::4],axis=2).reshape(n,-1),j.cost(b),d.min(2).reshape(n,-1),d.argmin(2).reshape(n,-1)/j.T])
    bins=lambda g:g.reshape(n,3,3,8,2).min((3,4)).reshape(n,9)
    bb=bins(d); aa=np.stack([bins(dist(a[:,t])) for t in range(2)],axis=1)
    edits=np.stack([np.where(flags[None,:,:],aa[:,t,None,:],bb[:,None,:]) for t in range(2)],axis=1)
    actions=prices(edits.reshape(n,2,46,3,3).min(-1)).argmin(-1)
    ref_clearance=np.stack([dist(ref[:,t]).min((2,3)) for t in range(2)],axis=1)
    return dict(x=x,b=b.reshape(n,9,16),a=a.reshape(n,2,9,16),actions=actions,r=r,
                base_clearance=bb,aux_clearance=aa,ref_clearance=ref_clearance)

def blocks(start,count):
    rows=[data(start+i,300) for i in range(count)]
    return {k:np.concatenate([v[k] for v in rows]) for k in rows[0]}

def conditional(d,p):
    return p*d['r']+(1-p)*d['r'][:,::-1]

def maskvalues(d,p):
    return np.take_along_axis(conditional(d,p),d['actions'],axis=2).mean(axis=1)

def reader_features(d,masks,t):
    selected=flags[masks];ids=np.where(selected)[1].reshape(-1,2)
    rows=np.arange(len(ids))[:,None]
    return np.column_stack([d['x'],selected, d['a'][rows,t,ids].reshape(len(ids),32)])

def fit(d):
    vals=maskvalues(d,.9);singles=np.flatnonzero(flags.sum(1)==1)
    h=model(71).fit(d['x'],vals[:,[0]]-vals[:,singles])
    joint=model(71).fit(d['x'],vals[:,[0]]-vals)
    direct=model(71).fit(d['x'],d['r'].mean(1))
    def choose(z):
        top=np.argsort(-h.predict(z['x']),axis=1,kind='stable')[:,:2]
        return np.searchsorted(MASKS,(1<<top).sum(1))
    m=choose(d)
    reader=model(71).fit(np.concatenate([reader_features(d,m,t) for t in range(2)]),
                         np.concatenate([conditional(d,.9)[:,t] for t in range(2)]))
    fixed=vals.mean(0).argmin()
    def evaluate(z):
        ix=np.arange(len(z['x'])); hm=choose(z);jm=joint.predict(z['x']).argmax(1)
        da=direct.predict(z['x']).argmin(1)
        readact=np.stack([reader.predict(reader_features(z,hm,t)).argmin(1) for t in range(2)],axis=1)
        out={}
        for p in [.5,.75,.9,1.]:
            v=maskvalues(z,p);cr=conditional(z,p)
            arms={'H':v[ix,hm],'Joint':v[ix,jm],'Fixed':v[:,fixed],
                  'Direct':z['r'].mean(1)[ix,da],'no_query_bound':z['r'].mean(1).min(1),
                  'same_read_Direct':np.take_along_axis(cr,readact[:,:,None],axis=2)[:,:,0].mean(1),
                  'signal_bound':cr.min(2).mean(1)}
            for k,a in arms.items():out[f'{p}_{k}']=a
        assert np.all(out['0.5_H']>=out['0.5_no_query_bound']-1e-8)
        return out
    return evaluate

def main():
    for phase,ts,es in [('A',6521000,6522000),('B',6531000,6532000)]:
        test=blocks(es,20)
        results=[fit(blocks(ts+6*k,6))(test) for k in range(4)]
        raw={key:np.stack([r[key] for r in results]) for key in results[0]}
        np.savez_compressed(P/f'intent_{phase}.npz',**raw)
        report={'means':{k:float(v.mean()) for k,v in raw.items()},'contrasts':{}}
        for kind in ['H','Joint']:
            for base in ['no_query_bound','Direct','same_read_Direct','Fixed']:
                delta=raw['0.9_'+kind]-raw['0.9_'+base]
                rng=np.random.default_rng(9127);boot=[]
                for _ in range(100):
                    w=rng.multinomial(4,np.full(4,.25),size=100)/4
                    u=np.einsum('bf,fs->bs',w,delta,optimize=False)
                    boot.extend(np.take_along_axis(u,rng.integers(u.shape[1],size=u.shape),axis=1).mean(1))
                report['contrasts'][kind+' minus '+base]={'delta':delta.mean(),'interval':np.quantile(boot,[.00625,.99375]).tolist(),'per_fit':delta.mean(axis=1).tolist()}
        (P/f'intent_{phase}.json').write_text(json.dumps(report,indent=2))
        print(phase,{k:v for k,v in report['means'].items() if k.startswith('0.9')},flush=True)

if __name__=='__main__':main()
