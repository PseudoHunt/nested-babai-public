#!/usr/bin/env python
"""
RCO (Helcig & Alistarh, arXiv 2605.00649, Alg. 1) over STEP WIDTHS of one entropy-coded 4-bit grid.

Unit   = a block of output rows of one weight matrix (--block_rows; 0 = whole layers).
Option = a multiplier on the searched 4-bit step (from the option database built by main.py --rco_db_options).
Cost   = entropy-coded bits; budget = mean ideal bpw (Shannon + scales/zeros/table). Loss = KL(FP || quantised) on TRAIN text.
Rows of one-sided layers (v/o/gate/up/down) are solved independently, so mixing options across rows is exact in the search;
q/k rows are coupled inside a head, so there it is an approximation that the final re-solve removes.
Bits of a block are priced with its option's per-tensor code table; the true entropy of the mixed tensor is recomputed at the
end and the budget tightened until the real value fits. No test data is read here.
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn.functional as F
import transformers
from rate import rate_tensor
from rco import normal, retract


def dp(score, cost, budget, ticks):
    """Multiple-choice knapsack, costs rounded to the NEAREST tick (unbiased over many units; real bits re-checked by caller)."""
    lo = cost.min(1, keepdims=True); slack = budget - lo.sum()
    if slack <= 0: return cost.argmin(1)
    c = np.rint((cost - lo) / slack * ticks).astype(np.int64); N, K = cost.shape
    best = np.zeros(ticks + 1); ch = np.zeros((N, ticks + 1), np.int8); cand = np.empty((K, ticks + 1))
    for i in range(N):
        cand.fill(-np.inf)
        for k in range(K):
            if c[i, k] <= ticks: cand[k, c[i, k]:] = best[: ticks + 1 - c[i, k]] + score[i, k]
        ch[i] = cand.argmax(0); best = cand.max(0)
    b = int(best.argmax()); z = np.zeros(N, np.int64)
    for i in range(N - 1, -1, -1): z[i] = ch[i, b]; b -= c[i, z[i]]
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True); ap.add_argument("--options", required=True); ap.add_argument("--base", required=True, help="uniform option to start from / beat")
    ap.add_argument("--model", required=True); ap.add_argument("--calib", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=None, help="mean ideal bpw; default = the base option's own")
    ap.add_argument("--block_rows", type=int, default=256); ap.add_argument("--steps", type=int, default=150); ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.1); ap.add_argument("--nheld", type=int, default=16); ap.add_argument("--nsur", type=int, default=2)
    ap.add_argument("--ticks", type=int, default=20000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"
    if os.environ.get("NB_GPU_LOCK"):
        import fcntl
        excl = open(os.environ["NB_GPU_LOCK"] + ".excl", "w"); fcntl.flock(excl, fcntl.LOCK_EX)
    opts = json.load(open(a.options)); names = [o["name"] for o in opts]; K = len(opts); b0 = names.index(a.base)
    load = lambda: transformers.AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
    ref, model = load(), load(); ref.config.use_cache = model.config.use_cache = False
    for p in [*ref.parameters(), *model.parameters()]: p.requires_grad_(False)
    keys = sorted(f[:-4] for f in os.listdir(f"{a.db}/{a.base}") if f.endswith(".npz"))
    assert len(keys) == 7 * model.config.num_hidden_layers, f"option database incomplete: {len(keys)} tensors"
    mods, refm = dict(model.named_modules()), dict(ref.named_modules())
    def mod(k): _, b, r = k.split(".", 2); return f"model.layers.{int(b)}.{r}"
    P = [mods[mod(k)].weight for k in keys]; W0 = [refm[mod(k)].weight for k in keys]; L = len(keys)

    store, unit, cost, share = [], [], [], []
    for i, k in enumerate(keys):
        row, bits_k, err_k = [], [], []
        for o in opts:
            d = np.load(f"{a.db}/{o['name']}/{k}.npz"); assert int(d["bits"]) == int(d["zero_bits"]) == 4
            c = torch.tensor(d["codes"], device=dev); s = torch.tensor(d["scale"], device=dev); z = torch.tensor(d["zero"], device=dev).float()
            n_row = c.shape[0]; br = a.block_rows if 0 < a.block_rows < n_row else n_row; nb = -(-n_row // br)
            h = torch.bincount(c.view(-1).long(), minlength=16).double(); tab = -(h / h.sum()).clamp_min(1e-12).log2()
            g = c.shape[1] // s.shape[1]; e = (s.unsqueeze(-1) * (c.view(n_row, -1, g).float() - z.unsqueeze(-1))).view_as(c) - W0[i].float()
            idx = torch.arange(n_row, device=dev) // br
            agg = lambda x: torch.zeros(nb, device=dev, dtype=torch.float64).index_add_(0, idx, x.double())
            side = torch.full((n_row,), s.shape[1] * 20 + 64 / n_row, device=dev)
            bits_k.append(agg(tab[c.long()].sum(1) + side)); err_k.append(agg((e ** 2).sum(1))); row.append((c, s, z))
        store.append((row, br)); B_, E_ = torch.stack(bits_k, 1), torch.stack(err_k, 1)
        dE = E_ - E_[:, b0:b0 + 1]; share.append((dE / dE.sum(0, keepdim=True).where(dE.sum(0, keepdim=True).abs() > 0, torch.ones(()).double().to(dev))).cpu().numpy())
        for u in range(nb): unit.append((i, u))
        cost.append(B_.cpu().numpy())
    n_tot = sum(p.numel() for p in P); cost = np.concatenate(cost) / n_tot; share = np.concatenate(share); N = len(unit)
    lay = np.array([u[0] for u in unit]); first = np.searchsorted(lay, np.arange(L)); C = torch.tensor(cost, device=dev)
    print(f"{L} tensors, {N} units, {K} options; uniform ideal bpw {dict(zip(names, cost.sum(0).round(3)))}", flush=True)

    def deq(i, j):
        c, s, z = store[i][0][j]; g = c.shape[1] // s.shape[1]
        return (s.unsqueeze(-1) * (c.view(c.shape[0], -1, g).float() - z.unsqueeze(-1))).view(c.shape)
    def rows_of(i, zv): nb = int((lay == i).sum()); return torch.tensor(zv[first[i]:first[i] + nb], device=dev).repeat_interleave(store[i][1])[: P[i].shape[0]]
    cur = [None] * L
    def assign(zv):
        for i in range(L):
            sel = tuple(zv[lay == i])
            if sel == cur[i]: continue
            r = rows_of(i, zv); w = torch.empty_like(P[i].data, dtype=torch.float32)
            for j in set(sel): w[r == j] = deq(i, int(j))[r == j]
            P[i].data = w.to(torch.bfloat16); cur[i] = sel
    def real_rate(zv):
        ideal = huff = ent = 0.0
        for i in range(L):
            r = rows_of(i, zv); c = torch.empty_like(store[i][0][0][0])
            for j in r.unique().tolist(): c[r == j] = store[i][0][j][0][r == j]
            q = rate_tensor(c.cpu().numpy(), store[i][0][0][1].cpu().numpy(), store[i][0][0][2].cpu().numpy(), 4, 128, 4)
            ideal += q["ideal_bpw"] * q["n"]; huff += q["huffman_bpw"] * q["n"]; ent += q["entropy_per_code"] * q["n"]
        return dict(ideal_bpw=ideal / n_tot, huffman_bpw=huff / n_tot, code_entropy=ent / n_tot)
    seqs = [x[0] for x in torch.load(a.calib)]; held, train = seqs[-a.nheld:], seqs[:-a.nheld]
    def kl(x):
        x = x.to(dev)
        with torch.no_grad(): lr = F.log_softmax(ref(x).logits[0].float(), -1)
        return (lr.exp() * (lr - F.log_softmax(model(x).logits[0].float(), -1))).sum(-1).mean()
    @torch.no_grad()
    def kl_eval(zv, xs): assign(zv); return float(np.mean([kl(x).item() for x in xs]))
    base = np.full(N, b0); budget = a.budget or real_rate(base)["ideal_bpw"]
    def decode(score):
        """allocation maximising score whose REAL mixed-table entropy fits the budget"""
        b = budget
        for _ in range(12):
            z = dp(score, cost, b, a.ticks); r = real_rate(z)
            if r["ideal_bpw"] <= budget + 1e-6: return z, r
            b -= (r["ideal_bpw"] - budget) * 1.05 + 1e-5
        raise RuntimeError("could not meet the entropy budget")
    res = dict(budget=budget, names=names, uniform={})
    for j, o in enumerate(names): z = np.full(N, j); res["uniform"][o] = dict(kl=kl_eval(z, held), **real_rate(z)); print("uniform", o, res["uniform"][o], flush=True)

    t0 = time.time(); sx = train[: a.nsur]; k0 = kl_eval(base, sx); S = np.zeros((N, K))      # layer swaps, split over blocks by error share
    for i in range(L):
        for j in range(K):
            if j != b0: z = base.copy(); z[lay == i] = j; S[lay == i, j] = (kl_eval(z, sx) - k0) * share[lay == i, j]
    print(f"surrogate {time.time() - t0:.0f}s", flush=True)
    zs, r = decode(-S); res["dp_surrogate"] = dict(kl=kl_eval(zs, held), **r); print("DP-surrogate", res["dp_surrogate"], flush=True)

    for p in P: p.requires_grad_(True)
    rng = np.random.default_rng(0); torch.manual_seed(0)
    al = retract(torch.tensor(-S / (np.abs(S).mean() + 1e-12), device=dev).clamp(-3, 3), C * N, budget * N)   # costs rescaled to O(1) per unit
    Cn, Bn = C * N, budget * N; m = torch.zeros_like(al); v = torch.zeros_like(al); t0 = time.time()
    for t in range(1, a.steps + 1):
        tau = max(0.01, 0.01 ** (t / a.steps)); grad = torch.zeros_like(al); ls = []
        for _ in range(a.g):
            ah = (al - torch.log(-torch.log(torch.rand_like(al).clamp(1e-12, 1 - 1e-12)))) / tau
            assign(dp(ah.cpu().numpy(), cost, budget, a.ticks)); loss = kl(train[rng.integers(len(train))]); loss.backward(); ls.append(loss.item())
            dz = torch.zeros_like(al)
            with torch.no_grad():
                for i in range(L):
                    G = P[i].grad.float(); nb = int((lay == i).sum()); idx = torch.arange(P[i].shape[0], device=dev) // store[i][1]
                    for j in range(K): dz[first[i]:first[i] + nb, j].index_add_(0, idx, (G * (deq(i, j) - W0[i].float())).sum(1).double())
                    P[i].grad = None
            ph = torch.softmax(ah, 1); grad += ph * (dz - (ph * dz).sum(1, keepdim=True)) / tau / a.g
        nn = normal(al, Cn); grad -= (grad * nn).sum() / (nn * nn).sum().clamp_min(1e-300) * nn
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        al = retract(al - a.lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-12), Cn, Bn)
        n2 = normal(al, Cn); m -= (m * n2).sum() / (n2 * n2).sum().clamp_min(1e-300) * n2
        if t % 10 == 0 or t == 1: print(f"step {t} tau {tau:.3f} KL {np.mean(ls):.4f} budget err {float((torch.softmax(al, 1) * Cn).sum() - Bn) / N:.1e} {time.time() - t0:.0f}s", flush=True)
    for p in P: p.requires_grad_(False)
    zr, r = decode(torch.log_softmax(al, 1).cpu().numpy()); res["rco"] = dict(kl=kl_eval(zr, held), **r); print("RCO", res["rco"], flush=True)
    for nm, z in (("dp_surrogate", zs), ("rco", zr)):
        print(nm, "units per option", {o: int((z == j).sum()) for j, o in enumerate(names)})
        json.dump({k: dict(name=nm, w_bits=4, lam=None, block_rows=store[i][1], scale_mult=[opts[j]["scale_mult"] for j in z[lay == i]]) for i, k in enumerate(keys)},
                  open(f"{a.out}/{nm}.json", "w"))
        res[nm]["z"] = z.tolist()
    json.dump(res, open(f"{a.out}/result.json", "w"))


if __name__ == "__main__":
    main()
