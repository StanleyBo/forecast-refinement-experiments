import io, json, hashlib, itertools, tarfile
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

P=Path(__file__).resolve().parent
INPUT=P/'inputs'
PAIRS=np.array(list(itertools.combinations(range(9),2)))
EGO=np.zeros((3,56,2),np.float32)
for i,f in enumerate([.35,.70,1.]):EGO[i,:,0]=20*np.linspace(0,1,56)**(1/f)
BINS=[slice(0,19),slice(19,37),slice(37,56)]

def costs(clear):
    return 100*(clear<3)+np.maximum(0,3-clear)

def prepare(split):
    f,=INPUT.rglob(f'G3_{split}_PACK.npz')
    with np.load(f) as z:
        def clear(k):
            d=np.linalg.norm(z[k].astype(float)-EGO,axis=-1)
            return np.stack([d[:,:,sl].min(2) for sl in BINS],axis=-1).reshape(-1,9)
        b=clear('base_prediction'); a=clear('aux_prediction')
        r=z['true_cost']-z['true_cost'].min(1,keepdims=True)
        x=np.column_stack([z['X'][:,0,:13],b,costs(b.reshape(-1,3,3).min(2))])
        assert np.array_equal(costs(b.reshape(-1,3,3).min(2)).argmin(1),z['base_action'])
        return dict(x=x,a=a,b=b,r=r,h=z['H'],ids=z['root_ids'],truth=z['true_cost'])

def feature(d,pair):
    mask=np.zeros_like(d['b'],bool); np.put_along_axis(mask,pair,True,1)
    return np.column_stack([d['x'],mask,np.where(mask,d['a'],0)])

def planner(d,pair):
    b=d['b'].copy()
    np.put_along_axis(b,pair,np.take_along_axis(d['a'],pair,1),1)
    return costs(b.reshape(-1,3,3).min(2)).argmin(1)

def fit(x,y):
    return ExtraTreesRegressor(n_estimators=96,min_samples_leaf=5,random_state=42111,n_jobs=3).fit(x,y)

def run():
    tr,va,te=[prepare(s) for s in ('TRAIN','VAL','TEST')]
    assert not any(set(a['ids'])&set(b['ids']) for a,b in itertools.combinations([tr,va,te],2))
    h=fit(tr['x'],tr['h'])
    def adaptive(d):return np.argsort(-h.predict(d['x']),axis=1,kind='stable')[:,:2]
    direct=fit(tr['x'],tr['r'])
    rng=np.random.default_rng(42111)
    samples=[PAIRS[rng.integers(len(PAIRS),size=len(tr['x']))] for _ in range(8)]+[adaptive(tr)]
    reader=fit(np.concatenate([feature(tr,ids) for ids in samples]),np.tile(tr['r'],(len(samples),1)))
    def act(d,pair):return reader.predict(feature(d,pair)).argmin(1)
    def loss(d,action):return d['r'][np.arange(len(action)),action]
    def tiled(d,pair):return np.broadcast_to(pair,(len(d['r']),2))
    validation=[[loss(va,fn(va,tiled(va,pair))).mean() for pair in PAIRS] for fn in (act,planner)]
    fi,fp=PAIRS[np.argmin(validation,axis=1)]
    ids=adaptive(te); fs=tiled(te,fi); ps=tiled(te,fp)
    changed=dict(te,a=te['a'].copy()); altered=changed['a']
    altered+=10000; np.put_along_axis(altered,ids,np.take_along_axis(te['a'],ids,1),1)
    assert np.array_equal(feature(te,ids),feature(changed,ids))
    acts=dict(direct=direct.predict(te['x']).argmin(1),adaptive_reader=act(te,ids),
        fixed_reader=act(te,fs),adaptive_planner=planner(te,ids),fixed_planner=planner(te,ps))
    losses={k:loss(te,v) for k,v in acts.items()}
    pairs=[('adaptive_reader','fixed_reader'),('fixed_reader','direct'),('adaptive_reader','direct'),
           ('adaptive_planner','fixed_planner'),('adaptive_reader','adaptive_planner')]
    def ci(a):
        rng=np.random.default_rng(42112)
        boots=np.concatenate([a[rng.integers(len(a),size=(100,len(a)))].mean(1) for _ in range(200)])
        return [float(a.mean()),*np.quantile(boots,[.005,.995])]
    summary=dict(means={k:v.mean() for k,v in losses.items()},fixed_reader=fi.tolist(),fixed_planner=fp.tolist(),
        contrasts={a+' minus '+b:ci(losses[a]-losses[b]) for a,b in pairs},validation=validation)
    np.savez_compressed(P/'g3_roots.npz',ids=te['ids'],**acts,**{k+'_loss':v for k,v in losses.items()})
    (P/'g3_results.json').write_text(json.dumps(summary,indent=2))
    print(summary['means'],summary['contrasts'],flush=True)

def reference():
    te=prepare('TEST')
    rawfile,=INPUT.rglob('G3_TEST_RAW.npz')
    with np.load(rawfile) as z:
        assert np.array_equal(z['root_ids'],te['ids'])
        q,p=[z['actions'][:,list(z['method_names']).index(m)] for m in ('QUERY','PLANNER')]
    lookup={r:i for i,r in enumerate(te['ids'])}
    names=json.loads((INPUT/'G3/G3_TEST_DATA_MANIFEST.json').read_text())
    hashes={r['root_id']:r['outcome_sha256'] for r in names}
    rng=np.random.default_rng(42619)
    splits=np.array([rng.permutation(32).reshape(2,16) for _ in range(8)])
    records=np.zeros((len(q),8,3));seen=set()
    with tarfile.open(INPUT/'G3/test_outcomes.tar') as tar:
        for member in tar:
            rid=member.name.removesuffix('.outcome.npz');i=lookup[rid]
            blob=tar.extractfile(member).read()
            assert i not in seen and hashlib.sha256(blob).hexdigest()==hashes[rid];seen.add(i)
            with np.load(io.BytesIO(blob)) as z:
                assert str(z['root_id'])==rid
                raw=z['raw_future'][...,:2]
                def price(y):return costs(np.linalg.norm(y.astype(float)-EGO,axis=-1).min(-1))
                np.testing.assert_allclose(price(z['mean_future'][...,:2]),te['truth'][i],atol=1e-7,rtol=0)
                # Sort within each half to retain original accumulation order.
                means=raw[:,np.sort(splits,axis=-1)].mean(3).transpose(1,2,0,3,4)
                c=price(means)
                records[i,:,0]=c[:,0].argmin(1)==c[:,1].argmin(1)
                records[i,:,1:]=c[:,:,p[i]]-c[:,:,q[i]]
    assert len(seen)==len(q)
    root=records.mean(1)
    rng=np.random.default_rng(42620)
    boots=np.concatenate([root[rng.integers(len(q),size=(100,len(q)))].mean(1) for _ in range(100)])
    out=dict(means=root.mean(0).tolist(),ci95=np.quantile(boots,[.025,.975],axis=0).tolist(),splits=splits.tolist())
    np.savez_compressed(P/'stream_pairs.npz',records=records,ids=te['ids'])
    (P/'stream_pairs.json').write_text(json.dumps(out,indent=2))
    print('complementary streams',out['means'],flush=True)
if __name__=='__main__':
    import sys
    if 'reference' in sys.argv:reference()
    else:run()
