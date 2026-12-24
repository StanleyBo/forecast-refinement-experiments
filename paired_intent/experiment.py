"""Validation-selected decision rules. Run as python -s experiment.py."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from junction import generate, cost, SCHEDULES, DT, T
from prior import MASKS, model

OUT=Path(__file__).resolve().parent
flags=(MASKS[:,None] & (1<<np.arange(9)))!=0
seeds=[71,83,97]
def prep(seed,n):
    s,b,a,y,_,_=generate(seed,n)
    east=-12+SCHEDULES[:,None]*DT*np.arange(1,T+1)
    def distances(v):
        return np.sqrt(east[...,None]**2+v**2)
    def bins(v):
        return distances(v).reshape(n,3,3,8,2).min(axis=(3,4)).reshape(n,9)
    d=distances(b)
    x=np.column_stack([s,b[:,:,3::4].reshape(n,-1),np.diff(b[:,:,3::4],axis=2).reshape(n,-1),cost(b),d.min(2).reshape(n,-1),d.argmin(2).reshape(n,-1)/T])
    return dict(s=s,b=bins(b),a=bins(a),y=bins(y),x=x,r=cost(y)-cost(y).min(axis=1,keepdims=True))

def prices(clear):
    return 30*(clear<2)+np.maximum(0,3-clear)**2+(6-SCHEDULES)*.7

def features(d,mode):
    return d['s'] if mode=='state' else np.column_stack([d['s'], d['b']])

def fit_neighbors(train,mode):
    scaler=StandardScaler().fit(features(train,mode))
    nn=NearestNeighbors(n_neighbors=64).fit(scaler.transform(features(train,mode)))
    return scaler,nn

def actions(train,test,mode,scaler,nn):
    ids=nn.kneighbors(scaler.transform(features(test,mode)),return_distance=False)
    ra=train['a']-train['b']
    ry=train['y']-train['b']
    output={}
    for start in range(0,len(ids),48):
        sample=slice(start,start+48)
        base=test['b'][sample]; rows=ids[sample]; n=len(base)
        aux=np.maximum(0,base[:,None,:]+ra[rows])
        ref=np.maximum(0,base[:,None,:]+ry[rows])
        true_cost=prices(ref.reshape(n,64,3,3).min(axis=-1))
        # Each neighbor supplies one paired hypothetical Aux and reference outcome.
        # Only Base and state are observed when the mask is chosen.
        gap=np.empty((n,64,len(MASKS)))
        for m,f in enumerate(flags):
            effective=np.where(f,aux,base[:,None,:])
            act=prices(effective.reshape(n,64,3,3).min(axis=-1)).argmin(axis=-1)
            gap[:,:,m]=np.take_along_axis(true_cost,act[:,:,None],axis=2)[:,:,0]
        for k in [4,12,32,64]:
            pick=gap[:,:k].mean(axis=1).argmin(axis=1)
            direct=true_cost[:,:k].mean(axis=1).argmin(axis=1)
            # Read only the purchased Aux cells to form the final planner input.
            f=flags[pick]
            edited=base.copy()
            edited[f]=test['a'][sample][f]
            actual=prices(edited.reshape(n,3,3).min(axis=-1)).argmin(axis=1)
            # Same purchased information for a flexible direct action rule:
            # weight reference draws by observed-vs-hypothetical Aux disagreement.
            error=(np.abs(aux[:,:k]-edited[:,None,:])*f[:,None,:]).sum(axis=2)
            for scale in [.05,.25,1.]:
                w=np.exp(-(error-error.min(axis=1,keepdims=True))/scale)
                post=(true_cost[:,:k]*w[:,:,None]).sum(axis=1).argmin(axis=1)
                output.setdefault(f'post:{mode}:{k}:{scale}',[]).append(post)
            for key,value in [('edit',actual),('direct',direct),('mask',MASKS[pick])]:
                output.setdefault(f'{key}:{mode}:{k}',[]).append(value)
    return {k:np.concatenate(v) for k,v in output.items()}

def main():
    tr=prep(64101,1800)
    fitted={m:fit_neighbors(tr,m) for m in ['state','geometry']}
    direct_trees=[model(s).fit(tr['x'],-tr['r']) for s in seeds]
    def score(seed,n):
        d=prep(seed,n)
        acts={}
        for mode,pair in fitted.items(): acts.update(actions(tr,d,mode,*pair))
        idx=np.arange(n)
        losses={k:d['r'][idx,a] for k,a in acts.items() if not k.startswith('mask:')}
        losses['original']=np.mean([d['r'][idx,m.predict(d['x']).argmax(1)] for m in direct_trees],axis=0)
        return losses,{k:a for k,a in acts.items() if k.startswith('mask:')}
    def combine(blocks):return {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    val=combine([score(s,450)[0] for s in range(6421101,6421107)])
    selected={}
    def choose(label,ks):selected[label]=min(ks,key=lambda k:val[k].mean())
    choose('edit',[k for k in val if k.startswith('edit:')])
    choose('strong_direct',['original']+[k for k in val if k.startswith('direct:')])
    # With the same purchased cells, validation may retain the unmodified planner.
    suffix=selected['edit'].split(':',1)[1]
    choose('same_access',[selected['edit'],selected['strong_direct']]+[k for k in val if k.startswith('post:'+suffix+':')])
    selected['original']='original'
    lock=dict(selected=selected,val={k:float(v.mean()) for k,v in val.items()})
    (OUT/'validation_lock.json').write_text(json.dumps(lock,indent=2))
    print('Validation lock',selected,flush=True)
    rows=[]; edit_count=[]
    for s in range(6421201,6421221):
        loss,masks=score(s,450)
        rows.append({name:loss[k] for name,k in selected.items()})
        edit_count.extend(int(m).bit_count() for m in masks['mask:'+suffix])
    values=combine(rows)
    np.savez_compressed(OUT/'heldout.npz',**values,edit_count=edit_count)
    output=dict(mean={k:float(v.mean()) for k,v in values.items()},edits=float(np.mean(edit_count)),contrasts={})
    for k in ['original','strong_direct','same_access']:
        v=values['edit']-values[k]; rng=np.random.default_rng(18101)
        draws=np.concatenate([v[rng.integers(len(v),size=(100,len(v)))].mean(axis=1) for _ in range(100)])
        output['contrasts'][k]=dict(delta=float(v.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),ci_adjusted=np.quantile(draws,[.0125,.9875]).tolist(),wtl=[int((v < -1e-6).sum()),int((np.abs(v)<=1e-6).sum()),int((v>1e-6).sum())])
    (OUT/'report.json').write_text(json.dumps(output,indent=2));print(output)

if __name__=='__main__':main()
