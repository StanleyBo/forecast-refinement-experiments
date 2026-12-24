"""Match query-reader training by root on the archived G3 cohort."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def readers():

    from sklearn.model_selection import StratifiedKFold
    from g3 import prepare, fit, feature

    tr, te = prepare('TRAIN'), prepare('TEST')
    assert set(tr['ids']).isdisjoint(te['ids'])
    group = np.array([s.split('_')[-2] for s in tr['ids']])
    folds = StratifiedKFold(n_splits=6, shuffle=True, random_state=881525)
    cohorts = [np.arange(len(group))] + [b for _, b in folds.split(group, group)]
    assert np.array_equal(np.sort(np.concatenate(cohorts[1:])), cohorts[0])
    arrays = dict(test_ids=te['ids'])
    report = []
    def positions(model, x):
        return np.argsort(-model.predict(x), axis=1, kind='stable')[:, :2]
    for k, ix in enumerate(cohorts):
        d = {key: value[ix] for key, value in tr.items()}
        pairs = np.empty((len(ix), 2), dtype=int)
        split = StratifiedKFold(n_splits=2, shuffle=True, random_state=881526)
        for a, b in split.split(ix, group[ix]):
            selector = fit(d['x'][a], d['h'][a])
            pairs[b] = positions(selector, d['x'][b])
        observed = positions(fit(d['x'], d['h']), te['x'])
        arrays[f'train_ids_{k}'] = d['ids']
        arrays[f'train_pairs_{k}'] = pairs
        arrays[f'test_pairs_{k}'] = observed
        acts, losses = {}, {}
        for arm in ('direct', 'base', 'aux'):
            if arm == 'direct':
                x, test_x = d['x'], te['x']
            else:
                source = 'a' if arm == 'aux' else 'b'
                x = feature(dict(d, a=d[source]), pairs)
                test_x = feature(dict(te, a=te[source]), observed)
            action = fit(x, d['r']).predict(test_x).argmin(axis=1)
            acts[arm] = action
            losses[arm] = te['r'][np.arange(len(action)), action]
            arrays[f'{arm}_actions_{k}'] = action
            arrays[f'{arm}_loss_{k}'] = losses[arm]
        contrasts = {}
        for ref in ['base', 'direct']:
            diff = losses['aux'] - losses[ref]
            row = dict(mean=diff.mean(), changed=int(sum(acts['aux'] != acts[ref])))
            if k == 0:
                rng = np.random.default_rng(881527)
                draws = np.concatenate([diff[rng.integers(len(diff), size=(100,len(diff)))].mean(axis=1)
                                        for _ in range(200)])
                row['interval'] = np.quantile(draws,[.0125,.9875]).tolist()
            contrasts[ref] = row
        report.append(dict(n=len(ix), means={a:v.mean() for a,v in losses.items()}, contrasts=contrasts))
    np.savez_compressed(ROOT/'reader_confirmation_roots.npz', **arrays)
    return report




if __name__ == "__main__":
    result = readers()
    (ROOT / "readers_confirmation.json").write_text(json.dumps(result, indent=2))
    print(result)
