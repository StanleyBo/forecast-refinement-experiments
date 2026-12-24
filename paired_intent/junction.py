"""Separate three-agent junction experiment. Fixed design, CPU only, no original test data used."""
from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
OUT=Path(__file__).resolve().parent
T=24
DT=.25
SCHEDULES=np.array([2.5,4.,5.5])
K=2

def simulate(state,noise,mode):
    # Shapes: scene, draw, candidate. Two northbound responders share a lane.
    lead0,rear0,v0,w0,state_gap=state.T
    v=np.broadcast_to(v0[:,None,None],noise.shape[:2]+(3,)).copy()
    w=np.broadcast_to(w0[:,None,None],v.shape).copy()
    lead=np.broadcast_to(lead0[:,None,None],v.shape).copy()
    rear=np.broadcast_to(rear0[:,None,None],v.shape).copy()
    result=[]
    for step in range(T):
        ego=-12+step*DT*SCHEDULES
        eta_ego=-ego/SCHEDULES
        eta_lead=-lead/np.maximum(v,1)
        conflict=(ego>-13)&(ego<3)&(lead<0)&(np.abs(eta_lead-eta_ego)<1.5)
        # The same latent response preference is paired across candidate schedules.
        yield_strength={'base':1.2,'aux':3.8,'ref':3.5}[mode]
        headway={'base':.55,'aux':1.25,'ref':1.1}[mode]
        brake=yield_strength*conflict*(1+.22*state_gap[:,None,None])
        lead_a=.85*(5-v)-brake
        rear_a=.85*(5-w)-1.1*np.maximum(0,2.0+headway*w-(lead-rear))
        lead_a+=noise[:,:,step,0,None];rear_a+=noise[:,:,step,1,None]
        v=np.clip(v+DT*lead_a,0,8);w=np.clip(w+DT*rear_a,0,8)
        lead+=DT*v;rear+=DT*w
        result.append(np.stack([lead.copy(),rear.copy()],axis=-1))
    return np.stack(result,axis=-2)

def cost(ys):
    # ys has (...,3,T,2). Ego moves east; both northbound vehicles cross x=0.
    east=-12+SCHEDULES[:,None]*DT*np.arange(1,T+1)
    dist=np.sqrt(east[...,None]**2+ys**2).min(axis=(-2,-1))
    return 30*(dist<2.)+np.maximum(0,3-dist)**2 + (6-SCHEDULES)*.7

def generate(seed,n):
    rng=np.random.default_rng(seed)
    lead=rng.uniform(-17,-5,n)
    state=np.column_stack([lead,lead-rng.uniform(4,11,n),rng.uniform(2,6,n),rng.uniform(2,6,n),rng.uniform(-1,1,n)])
    noise=rng.normal(0,.7,(n,32,T,2))
    zero=np.zeros((n,1,T,2))
    base=simulate(state,zero,'base')[:,0];aux=simulate(state,zero,'aux')[:,0]
    ref=simulate(state,noise,'ref');y=ref.mean(1)
    return state,base,aux,y,cost(ref).mean(1),np.stack([cost(ref[:,:k].mean(1)) for k in (8,16,32)])

def data(seed,n):
    s,b,a,y,stream,mc=generate(seed,n)
    truth=cost(y);bc=cost(b);ix=np.arange(n);ba=bc.argmin(1)
    def value(z):return truth.min(1)-truth[ix,cost(z).argmin(1)]
    vb=value(b);h=[];e=[];d=[]
    for cell in range(9):
        i,j=divmod(cell,3);seg=slice(j*8,(j+1)*8)
        z=b.copy();z[:,i,seg]=a[:,i,seg];h.append(value(z)-vb)
        z[:,i,seg]=y[:,i,seg];d.append(((vb < -1e-6) & (value(z) > -1e-6)).astype(float))
        e.append((np.abs(b[:,i,seg]-y[:,i,seg])-np.abs(a[:,i,seg]-y[:,i,seg])).mean((1,2)))
    rollout=b[:,:,3::4].reshape(n,-1)
    speed=np.diff(b[:,:,3::4],axis=2).reshape(n,-1)
    t=np.arange(1,T+1);east=-12+SCHEDULES[:,None]*DT*t
    dist=np.sqrt(east[...,None]**2+b**2)
    interaction=np.concatenate([dist.min(2).reshape(n,-1),dist.argmin(2).reshape(n,-1)/T],axis=1)
    x=np.column_stack([s,rollout,speed,bc,interaction])
    return x,{'H':np.array(h).T,'E':np.array(e).T,'D':np.array(d).T,'Direct':truth.min(1)[:,None]-truth},b,a,truth,stream,mc

def main():
    train=data(64101,1800);test=data(64102,900)
    x,labels,*_=train
    xt,_,base,aux,truth,stream,mc=test
    n=len(xt);idx=np.arange(n)
    acts=[]
    for mask in range(512):
        z=base.copy()
        for cell in range(9):
            if mask & (1<<cell):
                i,j=divmod(cell,3);z[:,i,j*8:j*8+8]=aux[:,i,j*8:j*8+8]
        acts.append(cost(z).argmin(1))
    act=np.stack(acts,axis=1);val=truth.min(1)[:,None]-truth[idx[:,None],act]
    count=np.array([i.bit_count() for i in range(512)])
    results=[]; arrays={}
    for seed in (71,83,97):
        pred={}
        for m in ['H','E','D','Direct','H_no_summaries']:
            key='H' if m=='H_no_summaries' else m
            feats=x[:,:-12] if m=='H_no_summaries' else x
            testfeats=xt[:,:-12] if m=='H_no_summaries' else xt
            model=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=4,random_state=seed,n_jobs=2).fit(feats,labels[key])
            pred[m]=model.predict(testfeats)
        for k in range(10):
            res=dict(seed=seed,k=k)
            for m,p in pred.items():
                if m=='Direct':
                    a=p.argmax(1);v=truth.min(1)-truth[idx,a]
                else:
                    order=np.argsort(-p,axis=1,kind='stable')[:,:k];masks=(1<<order).sum(1);v=val[idx,masks]
                res[m]=float(-v.mean())
                if k==2:arrays[f'{m}_{seed}']=v
            res['oracle_at_most']=float(-val[:,count<=k].max(1).mean());results.append(res)
    rng=np.random.default_rng(1611)
    delta=np.mean([arrays[f'H_{s}']-arrays[f'E_{s}'] for s in (71,83,97)],axis=0)
    ci=np.quantile([delta[rng.integers(n,size=n)].mean() for _ in range(10000)],[.025,.975]).tolist()
    np.savez_compressed(OUT/'junction_roots.npz',**arrays,base=val[:,0],oracle_k2=val[:,count<=2].max(1),true_cost=truth,stream_cost=stream,mc=mc)
    out=dict(train=1800,test=900,training_seeds=[71,83,97],rows=results,H_minus_E_seed_average=float(delta.mean()),paired_root_ci=ci,
             same_optimum_vs_32={str(k):float((mc[i].argmin(1)==mc[-1].argmin(1)).mean()) for i,k in enumerate((8,16))})
    (OUT/'junction.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
