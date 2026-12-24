"""Fresh junction test. Run beside junction.py with Python 3.12, numpy, sklearn."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import junction

OUT = Path(__file__).resolve().parent
MASKS = np.array([m for m in range(512) if m.bit_count() <= 2])
EXACT = np.array([m.bit_count() == 2 for m in MASKS])
SEEDS = (71, 83, 97)


def dataset(seed, size):
    x, labels, base, aux, truth, _, _ = junction.data(seed, size)
    acts = []
    for mask in MASKS:
        edited = base.copy()
        for cell in range(9):
            if mask & (1 << cell):
                plan, block = divmod(cell, 3)
                sl = slice(8 * block, 8 * (block + 1))
                edited[:, plan, sl] = aux[:, plan, sl]
        acts.append(junction.cost(edited).argmin(axis=1))
    action = np.stack(acts, axis=1)
    regret = truth - truth.min(axis=1, keepdims=True)
    by_mask = np.take_along_axis(regret, action, axis=1)
    return x, labels, regret, by_mask


def model(seed):
    return ExtraTreesRegressor(n_estimators=64, min_samples_leaf=4,
                               random_state=seed, n_jobs=2)


def paired_difference(loss, direct):
    delta = (loss - direct).mean(axis=0)
    rng = np.random.default_rng(20261122)
    boots = np.concatenate([delta[rng.integers(len(delta), size=(100,len(delta)))].mean(axis=1)
                            for _ in range(100)])
    return dict(mean=float(delta.mean()), ci95=np.quantile(boots,[.025,.975]).tolist(),
                wins_ties_losses=[int(v) for v in ((delta < -1e-6).sum(),
                                  (abs(delta) <= 1e-6).sum(), (delta > 1e-6).sum())])


def main():
    x, labels, _, train_regret = dataset(64101, 1800)
    # Per-scene gain from an edit set relative to the unedited forecast.
    joint_target = train_regret[:, [0]] - train_regret
    batches = [dataset(s, 450) for s in (2026112201,2026112202,2026112203,2026112204)]
    xt = np.concatenate([b[0] for b in batches])
    action_regret = np.concatenate([b[2] for b in batches])
    mask_regret = np.concatenate([b[3] for b in batches])
    idx = np.arange(len(xt))
    losses = {}
    choices = {}
    for seed in SEEDS:
        direct_act = model(seed).fit(x, labels['Direct']).predict(xt).argmax(axis=1)
        single = model(seed).fit(x, labels['H']).predict(xt)
        order = np.argsort(-single, axis=1, kind='stable')[:,:2]
        forced = (1 << order).sum(axis=1)
        scores = model(seed).fit(x, joint_target).predict(xt)
        selected = dict(H=forced,
                        joint_up_to_two=MASKS[scores.argmax(axis=1)],
                        joint_exact_two=MASKS[EXACT][scores[:,EXACT].argmax(axis=1)])
        choices[f'Direct_{seed}'] = direct_act
        losses.setdefault('Direct', []).append(action_regret[idx,direct_act])
        for method, masks in selected.items():
            choices[f'{method}_{seed}'] = masks
            losses.setdefault(method, []).append(mask_regret[idx,np.searchsorted(MASKS,masks)])
    oracle = mask_regret.min(axis=1)
    losses['oracle'] = [oracle]*len(SEEDS)
    arrays = {k:np.array(v) for k,v in losses.items()}
    results = {k:dict(regret=float(v.mean()), per_seed=v.mean(axis=1).tolist(),
                      difference_vs_direct=paired_difference(v,arrays['Direct']))
               for k,v in arrays.items()}
    results['joint_minus_H'] = paired_difference(arrays['joint_up_to_two'],arrays['H'])
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(OUT/'scene_results.npz', **arrays, **choices,
                        mask_regret=mask_regret,mask_ids=MASKS,action_regret=action_regret)
    print(json.dumps(results,indent=2),flush=True)


if __name__ == '__main__':
    main()
