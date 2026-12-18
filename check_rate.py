"""Run from the pinned repo root with Python and NumPy."""
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path("scripts").resolve()))
from rate import huffman_lengths, rate_tensor


def lengths(h):
    # One pseudocount permits every symbol. Charge only the real counts.
    L = huffman_lengths(np.asarray(h, dtype=np.int64) + 1)
    return np.array([L[i] for i in range(16)], dtype=np.int64)


def audit(path):
    layers = json.loads(Path(path).read_text())["per_layer"]
    costs = Counter()
    odd = top = top_bits = other_min = other_max = extra = 0
    for key, row in layers.items():
        h = np.asarray(row["hist"], dtype=np.int64)
        L = lengths(h)
        original = huffman_lengths(h)
        extra += int(h @ L) - sum(int(h[i]) * original[i] for i in original)
        odd += int(h[1::2].sum())
        top += int(h[15])
        top_bits += int(h[15] * (L[15]-L[14]))
        for f in range(1, 16, 2):
            b = [int(L[f]-L[c]) for c in [f-1, f+1] if c < 16]
            costs.update(b)
            if f != 15:
                other_min += int(h[f])*min(b)
                other_max += int(h[f])*max(b)
        if key == "layers.00.mlp.down_proj":
            print("Layer 0 down lengths", L.tolist())
    print(path, "odd", odd, "code 15", top, "share", top/odd,
          "mean 14->15 price", top_bits/top, "incremental share bounds",
          (top_bits/(top_bits+other_max), top_bits/(top_bits+other_min)),
          "price classes", sorted(costs), "tree overhead in bits", extra)


def relax(s, cost, budget, tau):
    """Interior equality constraint. Scores and costs are in original orientation."""
    b = np.asarray(cost, dtype=np.float64)
    if not (np.minimum(b, 0).sum() < budget < np.maximum(b, 0).sum()):
        raise ValueError("Choose a feasible interior incremental budget")
    def p_at(lam):
        return np.exp(-np.logaddexp(0., (lam*b-s)/tau))
    lo, hi = -1., 1.
    while b @ p_at(lo) < budget:
        lo *= 2
    while b @ p_at(hi) > budget:
        hi *= 2
    for _ in range(64):
        mid = (lo+hi)/2
        if b @ p_at(mid) > budget:
            lo = mid
        else:
            hi = mid
    return p_at(hi)


def vjp(g, p, b, tau):
    d = p*(1-p)/tau
    den = d @ (b*b)
    if den < 1e-20:
        raise ArithmeticError("Saturated budget. Raise temperature or check the cap.")
    return d*(g - b*((d*b) @ g)/den)


def select(s, p, b, budget):
    # Reverse negative-price choices so a counted action always costs bits.
    cost = np.abs(b)
    prob = np.where(b < 0, 1-p, p)
    scores = np.where(b < 0, -s, s)
    hard = scores > 0
    left = int(budget) - int(b[b < 0].sum())
    for c in np.unique(cost[cost > 0]):
        ids = np.flatnonzero(cost == c)
        k = min(int(np.floor(prob[ids].sum(dtype=np.float64))), left//int(c))
        hard[ids] = False
        if k:
            idx = np.argpartition(scores[ids], -k)[-k:]
            hard[ids[idx]] = True
        left -= int(c)*k
    mask = hard ^ (b < 0)
    assert int(b @ mask) == int(budget)-left and left >= 0
    return mask, left


def checks():
    rng = np.random.default_rng(27)
    errors, slacks, savings = [], [], []
    for j in range(100):
        n = 4096
        s, g, v = rng.normal(size=(3,n))
        b = rng.integers(1, 9, n)
        if j % 2:
            b[:1000] *= -1
            b[1000:1100] = 0
        B = int(rng.uniform(.05, .6) * b[b > 0].sum())
        tau = rng.uniform(.3,1.1)
        p = relax(s,b,B,tau)
        assert abs(b @ p-B) < 1e-7
        grad = vjp(g,p,b,tau)
        assert abs(grad @ b) < 1e-8
        eps = 1e-5
        fd = g @ (relax(s+eps*v,b,B,tau)-relax(s-eps*v,b,B,tau))/(2*eps)
        errors.append(abs(grad @ v - fd))
        m, slack = select(s,p,b,B)
        assert slack < sum(set(abs(b)))
        slacks.append(slack)
    for j in range(100):
        n = 8192
        c = 2*rng.integers(0,8,n)
        f = np.where(c == 0, 1, c + rng.choice([-1,1],n))
        s = rng.standard_normal(n)
        anchor = np.where(rng.random(n) < .04,f,c)
        L = lengths(np.bincount(anchor,minlength=16))
        b = L[f]-L[c]
        B = int(L[anchor].sum()-L[c].sum())
        p = relax(s,b,B,.7)
        m, left = select(s,p,b,B)
        codes = np.where(m,f,c)
        overhead = 64 + 19*(n//128)
        cap = int(L[anchor].sum()) + overhead
        fixed = int(L[codes].sum()) + overhead
        scale = np.ones((1,n//128))
        r = rate_tensor(codes,scale,np.zeros_like(scale),4,128,3)
        rebuilt = round(n*r["huffman_bpw"])
        assert rebuilt <= fixed <= cap and fixed == cap-left
        savings.append(fixed-rebuilt)
    print("100 VJP and rounding checks. Max absolute directional error", max(errors),
          "max slack (bits)", max(slacks))
    print("100 synthetic nested streams passed checks with rate_tensor,",
          "min/max bits saved by rebuilding", min(savings),max(savings))
    assert max(errors) < 1e-5


if __name__ == "__main__":
    for tag in ("local_C_l0.0759_s0", "local_C_p8_s0"):
        audit(f"results/runs/{tag}/rate.json")
    checks()
