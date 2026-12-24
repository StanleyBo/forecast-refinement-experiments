import json
from pathlib import Path

import numpy as np
from g3 import prepare, INPUT, P, planner


def shuffle():
    d = prepare("TEST")
    n = len(d["x"])
    ix = np.arange(n)
    with np.load(next(INPUT.rglob("G3_TEST_RAW.npz"))) as z:
        assert np.array_equal(z["root_ids"], d["ids"])
        names = list(z["method_names"])
        acts = z["actions"]
        m = z["query_cells"]
        fam = z["aliases"]
        published = z["aux_shuffle_permutation"]
    base = d["r"][ix, acts[:, names.index("BASE")]]

    def score(a, mask):
        act = planner(dict(d, a=a), mask)
        return base - d["r"][ix, act], act

    def perm(rng):
        out = ix.copy()
        for name in np.unique(fam):
            order = rng.permutation(ix[fam == name])
            out[order] = np.roll(order, 1)
        return out

    result = []
    for i in range(33):
        donor = published if i == 0 else perm(np.random.default_rng(351000 + i))
        mask_perm = perm(np.random.default_rng(352000 + i))
        assert np.all(donor != ix) and np.all(mask_perm != ix)
        v = np.empty((n, 2, 2))
        for a, content in enumerate([d["a"], d["a"][donor]]):
            for b, mask in enumerate([m, m[mask_perm]]):
                v[:, a, b], ac = score(content, mask)
                if i == 0 and b == 0:
                    assert np.array_equal(ac, acts[:, names.index(["QUERY", "QUERY_SHUFFLED_AUX"][a])])
        result.append(v)
    result = np.stack(result)
    np.savez_compressed(P / "location_controls.npz", gains=result, ids=d["ids"])
    return dict(
        published=result[0].mean(0).tolist(),
        fresh=result[1:].mean((0, 1)).tolist(),
        fresh_by_draw=result[1:].mean(1).tolist(),
    )


if __name__ == "__main__":
    out = shuffle()
    (P / "location_controls.json").write_text(json.dumps(out, indent=2))
    print("location_controls", out.get("fresh"), flush=True)
