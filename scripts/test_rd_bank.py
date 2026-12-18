"""CPU control. Run with OPENBLAS_NUM_THREADS=1 python scripts/test_rd_bank.py."""
from itertools import product
from pathlib import Path
import json
import tempfile

import numpy as np
from rd_bank import allocate, row_hist, entropy_bits, build, materialize, freeze_raw

WIDTHS = [1., 1.2, 1.6, 1.8, 1.4]


def solve(w, s, u):
    x = w.copy()
    q = np.empty_like(w)
    codes = np.empty_like(w, dtype=np.uint8)
    for j in range(w.shape[1]):
        sj = s[:, j//128]
        c = np.clip(np.rint(x[:, j]/sj) + 8, 0, 15)
        codes[:, j] = c
        q[:, j] = sj * (c-8)
        e = (x[:, j]-q[:, j])/u[j,j]
        x[:, j:] -= e[:, None] * u[j, j:]
    return q, codes


def base_scales(w, h):
    # Same 100 range fractions, floor/ceil zeros and g128 Hessian score
    # as grid_search on ordinary nonzero Gaussian rows, in float64.
    x = w.reshape(-1,128)
    lo = np.minimum(x.min(1),0.)[:,None]
    hi = np.maximum(x.max(1),0.)[:,None]
    best = np.full(len(x),np.inf)
    scales = np.zeros(len(x))
    for i in range(100):
        p = 1-i/100
        s = (p*hi-p*lo)/15
        for rounding in [np.floor,np.ceil]:
            z = rounding(-p*lo/s)
            e = s*(np.clip(np.rint(x/s)+z,0,15)-z)-x
            score = ((e @ h[:128,:128])*e).sum(1)
            improve = score < best
            scales[improve] = s[improve,0]
            best[improve] = score[improve]
    return scales.reshape(len(w),-1)


def generate(seed):
    rng = np.random.default_rng(seed)
    rows, d = 1024, 256
    w = rng.standard_normal((rows, d))
    h = 0.6 ** np.abs(np.subtract.outer(np.arange(d),np.arange(d))) + np.eye(d)*.01
    u = np.linalg.cholesky(np.linalg.inv(h)).T
    s = base_scales(w,h)
    ds, hs = [], []
    for m in WIDTHS:
        q,c = solve(w,s*m,u)
        ds.append((((q-w) @ h) * (q-w)).sum(1))
        hs.append(row_hist(c,rows))
    loss = np.stack(ds,1)
    hist = np.stack(hs,1)
    return loss, hist, rng.normal(size=(rows,1))


def trial(data, spread):
    loss, hist, noise = data
    # Positive row rescaling multiplies distortion by its square, leaving
    # integer codes invariant in this one-sided scale-equivariant solver.
    loss = loss * np.exp(2*spread*noise)
    rows, d = len(loss), 256
    base = len(WIDTHS)-1
    cap = entropy_bits(hist[:, base].sum(0))
    # Exhaust all 625 assignments over four blocks, using the true mixed entropy.
    ix = np.array(list(product(range(len(WIDTHS)),repeat=4)))
    bh = hist.reshape(4,256,-1,16).sum(1)
    bd = loss.reshape(4,256,-1).sum(1)
    rates = np.array([entropy_bits(hh) for hh in bh[np.arange(4),ix].sum(1)])
    oracle = bd[np.arange(4),ix].sum(1)[rates<=cap+1e-7].min()
    z = allocate(loss,hist,base)
    val = loss[np.arange(rows),z].sum()
    bits = entropy_bits(hist[np.arange(rows),z].sum(0))
    assert val <= loss[:,base].sum()+1e-7 and bits <= cap+1e-7
    # Exact mix vs current per-width pricing for a fixed 50/50 split.
    mix = np.r_[np.zeros(rows//2,int),np.full(rows//2,3)]
    p = hist.sum(0)/(rows*d)
    hh = hist[np.arange(rows),mix]
    gap = entropy_bits(hh.sum(0)) + (hh*np.log2(np.maximum(p[mix],1e-12))).sum()
    return (100*(1-val/oracle), (cap-bits)/(rows*d), gap/(rows*d))


def smoke():
    rng = np.random.default_rng(9)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        opts = Path(__file__).with_name('step_options.json')
        for i,o in enumerate(json.loads(opts.read_text())):
            sub = root / 'db' / o['name']
            sub.mkdir(parents=True)
            for j,units in enumerate([32,4]):
                np.savez(sub/f'layers.00.{j}.npz',bits=4,zero_bits=4,
                         codes=rng.integers(0,16-i,(32,256),dtype=np.uint8),
                         scale=np.full((32,2),i+1.),zero=np.full((32,2),8,dtype=np.uint8),
                         rd_loss=rng.normal(size=units))
        build(root/'db',opts,root/'bank')
        rec=json.loads((root/'bank/records.json').read_text())
        (root/'pick').write_text(json.dumps({k:{'name':'rd_x1.4'} for k in rec}))
        materialize(root/'bank',root/'pick',root/'frozen')
        for key,v in rec.items():
            q = v['rd_x1.4']
            assert q['loss'] <= q['anchor_loss'] + 1e-8
            assert q['ideal_bpw'] <= v['x1.4']['ideal_bpw'] + 1e-8
            widths = np.repeat(q['scale_mult'],q['block_rows'])
            with np.load(root/'frozen'/(key+'.npz')) as data:
                assert np.array_equal(data['scale'][:,0],[WIDTHS.index(m)+1 for m in widths])
                for m in set(widths):
                    with np.load(root/'db'/f'x{m}'/(key+'.npz')) as src:
                        assert np.array_equal(data['codes'][widths==m],src['codes'][widths==m])
        raw = {k: {'block_rows':16, 'scale_mult':[1.0,1.8]} for k in rec}
        (root/'raw').write_text(json.dumps(raw))
        freeze_raw(root/'db',root/'raw',root/'control')
        for key in rec:
            with np.load(root/'control'/(key+'.npz')) as d:
                assert (d['scale'][:16] == 1).all() and (d['scale'][16:] == 4).all()
        raw = {k: {'name':'x1.4','scale_mult':1.4} for k in rec}
        (root/'raw').write_text(json.dumps(raw))
        freeze_raw(root/'db',root/'raw',root/'plain')
        for key in rec:
            with np.load(root/'plain'/(key+'.npz')) as d:
                assert (d['scale'] == 5).all()
    print('row/head assembly, both controls and replay metadata passed')


if __name__ == '__main__':
    smoke()
    cases = [generate(seed) for seed in range(8)]
    for spread in [0.,.25,.5]:
        results = np.array([trial(case,spread) for case in cases])
        print('log std',spread,'reduction % vs best 256-row, unused bpw, 50/50 price gap bpw')
        print('mean',results.mean(0),'min',results.min(0),'max',results.max(0))
