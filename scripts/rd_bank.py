"""Build full W4 tensor options for scripts/rco.py from a scored step-width DB."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from rate import rate_tensor


def entropy_bits(h):
    v = h[h > 0].astype(np.float64)
    return -float(v @ np.log2(v / v.sum()))


def row_hist(codes, n_units):
    """One unit = one output row, or a complete head in two-sided projections."""
    groups = codes.reshape(n_units, -1)
    return np.stack([np.bincount(x, minlength=16) for x in groups])


def allocate(loss, hist, anchor, rounds=3):
    """At most anchor's ideal bits. Always keep the uniform fallback.

    With the table frozen, bisection finds a feasible price, not a knapsack
    optimum. Refresh only after checking the exact mixed entropy and loss.
    """
    n, k = loss.shape
    if hist.shape != (n, k, 16) or not np.isfinite(loss).all():
        raise ValueError("bad costs")
    idx = np.arange(n)
    best = np.full(n, anchor, dtype=int)
    limit = entropy_bits(hist[:, anchor].sum(0))
    value = loss[:, anchor].sum()
    for _ in range(rounds):
        h = hist[idx, best].sum(0)
        table = -np.log2((h + 0.5) / (h.sum() + 8))
        cost = hist @ table
        # Smoothing can place the anchor above the nominal limit.
        # Permit at least the incumbent here and check true bits below.
        cap = max(limit, float(cost[idx, best].sum()))
        def choose(price):
            z = np.argmin(loss + price * cost, axis=1)
            return z, cost[idx, z].sum() <= cap
        trial, feasible = choose(0.)
        if not feasible:
            lo, hi = 0., np.ptp(loss, axis=1).max() / max(np.ptp(cost, axis=1).max(), 1e-30)
            for _ in range(64):
                trial, feasible = choose(hi)
                if feasible:
                    break
                hi *= 2
            if not feasible:
                break
            for _ in range(32):
                mid = (lo + hi) / 2
                cand, ok = choose(mid)
                if ok:
                    trial, hi = cand, mid
                else:
                    lo = mid
        v = loss[idx, trial].sum()
        if v >= value or entropy_bits(hist[idx, trial].sum(0)) > limit + 1e-7:
            break
        best, value = trial, v
    return best


def build(db, options, out):
    opts = json.loads(options.read_text())
    names = [o["name"] for o in opts]
    if len(set(names)) != len(opts) or names[-1] != 'x1.4':
        raise ValueError('use step_options.json with x1.4 propagated last')
    files = sorted((db / names[-1]).glob("layers.*.npz"))
    if not files:
        raise ValueError('no input tensors')
    out.mkdir(parents=True, exist_ok=False)
    menu = [{"name": "rd_" + x} for x in names] + [{"name": "x1.4"}]
    for o in menu:
        (out / o["name"]).mkdir()
    rates = {o['name']: 0.0 for o in menu}
    n = 0
    records = {}
    for f in files:
        data = []
        for name in names:
            with np.load(db / name / f.name) as d:
                if int(d["bits"]) != 4 or int(d["zero_bits"]) != 4:
                    raise ValueError('expected native W4')
                data.append({x: d[x] for x in ('codes', 'scale', 'zero', 'rd_loss')})
        loss = np.stack([d['rd_loss'] for d in data], axis=1).astype(float)
        u = len(loss)
        rows, cols = data[0]["codes"].shape
        ng = data[0]["scale"].shape[1]                      # 128-column groups, or 1 group per row (per-channel)
        if rows % u or cols % ng or any(d["codes"].shape != (rows, cols) or
                d["scale"].shape != (rows, ng) or
                d["zero"].shape != d["scale"].shape for d in data):
            raise ValueError(f"bad dimensions in {f}")
        hist = np.stack([row_hist(d['codes'], u) for d in data], axis=1)
        n += rows * cols
        records[f.stem] = {}
        for j, o in enumerate(menu):
            a = min(j, len(opts)-1)
            z = allocate(loss, hist, a) if j < len(opts) else np.full(u, a)
            sel = z.repeat(rows // u)
            mixed = {}
            for field in ('codes', 'scale', 'zero'):
                v = np.empty_like(data[0][field])
                for i in np.unique(sel):
                    v[sel == i] = data[i][field][sel == i]
                mixed[field] = v
            dest = out / o['name'] / f.name
            np.savez_compressed(dest, bits=4, zero_bits=4, **mixed)
            r = rate_tensor(**mixed, bits=4, group_size=cols // ng, zero_bits=4)
            rates[o["name"]] += r['ideal_bpw'] * r['n']
            records[f.stem][o['name']] = dict(name=o['name'], w_bits=4, lam=None,
                block_rows=rows // u, scale_mult=[opts[t]['scale_mult'] for t in z],
                loss=float(loss[np.arange(u), z].sum()), anchor_loss=float(loss[:, a].sum()),
                ideal_bpw=r["ideal_bpw"], huffman_bpw=r["huffman_bpw"])
    rates = {k: x/n for k, x in rates.items()}
    for name, obj in [('options', menu), ('records', records), ('rates', rates)]:
        (out / (name+'.json')).write_text(json.dumps(obj, indent=1))
    print(json.dumps(rates, indent=1))


def materialize(bank, choice, out):
    z = json.loads(choice.read_text())
    records = json.loads((bank/'records.json').read_text())
    if set(z) != set(records):
        raise ValueError('incomplete selection')
    out.mkdir(parents=True, exist_ok=False)
    replay = {}
    for key, option in z.items():
        name = option['name']
        rec = records[key][name]
        replay[key] = {k: rec[k] for k in ('name','w_bits','lam','block_rows','scale_mult')}
        shutil.copyfile(bank/name/(key+'.npz'), out/(key+'.npz'))
    (out/'replay.json').write_text(json.dumps(replay))


def freeze_raw(db, choice, out):
    """Reproduce the plain-tensor or 256-row search without a fresh solve."""
    z = json.loads(choice.read_text())
    out.mkdir(parents=True, exist_ok=False)
    for key, opt in z.items():
        mult = opt['scale_mult']
        if not isinstance(mult, list):
            shutil.copyfile(db / opt['name'] / (key+'.npz'), out / (key+'.npz'))
            continue
        sel = np.repeat(mult, opt['block_rows'])
        mix = {}
        for m in np.unique(sel):
            with np.load(db / f'x{m}' / (key+'.npz')) as d:
                for field in ('codes','scale','zero'):
                    values = d[field]
                    if field not in mix:
                        mix[field] = np.empty_like(values)
                    take = sel[:len(values)] == m
                    mix[field][take] = values[take]
        np.savez_compressed(out / (key+'.npz'), bits=4, zero_bits=4, **mix)
    (out/'replay.json').write_text(json.dumps(z))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['build','select','raw'])
    p.add_argument('source', type=Path)
    p.add_argument('config', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    {'build': build, 'select': materialize, 'raw': freeze_raw}[a.action](a.source, a.config, a.out)
