#!/usr/bin/env python
"""
Riemannian Constrained Optimization (Helcig & Alistarh, arXiv 2605.00649, Alg. 1) over per-layer nested-Babai options,
with the measured entropy-coded rate of every (layer, option) as the cost and total entropy as the budget.
Differences from the paper: costs c_ik are per group (the retraction shift a_ik += t c_ik is still monotone:
dC/dt = sum_i w_i Var_{p_i}[c_i] >= 0). Loss = KL(FP || quantised) on the wikitext2 TRAIN calibration cache.
No test data is read here. Also writes a DP-on-surrogate allocation (single-swap KL) as the non-RCO baseline.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
import transformers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rate import rate_tensor


def dp_solve(score, cost, budget, ticks=20000):
    """max sum score[i,k_i] s.t. sum cost[i,k_i] <= budget (costs in budget units, rounded UP so it is always feasible)."""
    lo = cost.min(1, keepdims=True)
    slack = budget - lo.sum()
    assert slack >= 0, "budget below cheapest assignment"
    c = np.ceil((cost - lo) / slack * ticks - 1e-9).astype(np.int64)
    N, K = cost.shape
    best = np.zeros(ticks + 1); ch = np.zeros((N, ticks + 1), np.int8)
    for i in range(N):
        cand = np.full((K, ticks + 1), -np.inf)
        for k in range(K):
            if c[i, k] <= ticks:
                cand[k, c[i, k]:] = best[: ticks + 1 - c[i, k]] + score[i, k]
        ch[i] = cand.argmax(0); best = cand.max(0)
    b = int(best.argmax()); z = np.zeros(N, np.int64)
    for i in range(N - 1, -1, -1):
        z[i] = ch[i, b]; b -= c[i, z[i]]
    return z


def retract(a, C, B):
    lo, hi = -2000.0, 2000.0
    for _ in range(80):
        t = (lo + hi) / 2
        if (torch.softmax(a + t * C, 1) * C).sum() > B: hi = t
        else: lo = t
    return a + (lo + hi) / 2 * C


def normal(a, C):
    p = torch.softmax(a, 1)
    return p * (C - (p * C).sum(1, keepdim=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="w3", help="Reference option for KL swaps (x1.4 for step DB)")
    ap.add_argument("--db", required=True); ap.add_argument("--options", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--calib", required=True)
    ap.add_argument("--budgets", type=float, nargs="+", required=True, help="mean ideal bpw (Shannon + side info)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=150); ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.1); ap.add_argument("--nheld", type=int, default=16)
    ap.add_argument("--nsur", type=int, default=2); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.environ.get("NB_GPU_LOCK"):      # wait for any run holding the GPU exclusively-with-us lock
        import fcntl
        excl = open(os.environ["NB_GPU_LOCK"] + ".excl", "w"); print("waiting for GPU", flush=True); fcntl.flock(excl, fcntl.LOCK_EX)
    opts = json.load(open(a.options)); names = [o["name"] for o in opts]; K = len(opts); base_idx = names.index(a.base)
    records_path = os.path.join(a.db, 'records.json')
    records = json.load(open(records_path)) if os.path.exists(records_path) else None
    keys = sorted(set.intersection(*[{os.path.basename(f)[:-4] for f in glob.glob(f"{a.db}/{n}/*.npz")} for n in names]))
    if not a.smoke: assert len(keys) == 112, len(keys)
    N = len(keys); dev = "cuda"

    load = lambda: transformers.AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
    ref, model = load(), load()
    model.config.use_cache = ref.config.use_cache = False
    for p in list(ref.parameters()) + list(model.parameters()): p.requires_grad_(False)
    mods = dict(model.named_modules()); refm = dict(ref.named_modules())
    def modname(k): _, b, r = k.split(".", 2); return f"model.layers.{int(b)}.{r}"
    P = [mods[modname(k)].weight for k in keys]; W0 = [refm[modname(k)].weight for k in keys]

    store, ideal, huff = [], np.zeros((N, K)), np.zeros((N, K))
    code_h = np.zeros((N, K)); n = np.zeros(N)
    for i, k in enumerate(keys):
        row = []
        for j, o in enumerate(names):
            d = np.load(f"{a.db}/{o}/{k}.npz"); bits, zb = int(d["bits"]), int(d["zero_bits"])
            r = rate_tensor(d["codes"], d["scale"], d["zero"], bits, 128, zb)
            ideal[i, j], huff[i, j], code_h[i, j], n[i] = r["ideal_bpw"], r["huffman_bpw"], r["entropy_per_code"], r["n"]
            nested = zb < bits
            s = torch.tensor(d["scale"], device=dev) / (2 if nested else 1); z = torch.tensor(d["zero"], device=dev).float() * (2 if nested else 1)
            row.append((torch.tensor(d["codes"], device=dev), s, z))
        store.append(row)
    w = n / n.sum(); cost = w[:, None] * ideal            # cost in mean-bpw units
    C = torch.tensor(cost, device=dev, dtype=torch.float64)
    print(f"{N} tensors, {K} options; all-option mean ideal bpw:", {o: round(float(cost[:, j].sum()), 3) for j, o in enumerate(names)}, flush=True)

    def deq(i, j):
        c, s, z = store[i][j]; do, di = c.shape; g = di // s.shape[1]
        return (s.unsqueeze(-1) * (c.view(do, -1, g).float() - z.unsqueeze(-1))).view(do, di)
    cur = [None] * N
    def assign(zv):
        for i in range(N):
            if cur[i] != zv[i]: P[i].data = deq(i, zv[i]).to(torch.bfloat16); cur[i] = zv[i]

    seqs = [x[0] for x in torch.load(a.calib)]
    held, train = seqs[-a.nheld:], seqs[:-a.nheld]
    def kl(x):
        x = x.to(dev)
        with torch.no_grad(): lr = F.log_softmax(ref(x).logits[0].float(), -1)
        lq = F.log_softmax(model(x).logits[0].float(), -1)
        return (lr.exp() * (lr - lq)).sum(-1).mean()
    @torch.no_grad()
    def kl_eval(zv, xs): assign(zv); return float(np.mean([kl(x).item() for x in xs]))

    # sanity: assembled base must give a finite, stable KL; also the per-option uniform points
    stats = lambda z: dict(ideal_bpw=float((w * ideal[range(N), z]).sum()), huffman_bpw=float((w * huff[range(N), z]).sum()),
                           code_entropy=float((w * code_h[range(N), z]).sum()))
    res = {"uniform": {}}
    for j, o in enumerate(names):
        z = np.full(N, j); res["uniform"][o] = dict(kl=kl_eval(z, held), **stats(z)); print("uniform", o, res["uniform"][o], flush=True)

    # surrogate: single-swap KL from the base model
    t0 = time.time(); base = np.full(N, base_idx); sx = train[: a.nsur]; b0 = kl_eval(base, sx); S = np.zeros((N, K))
    for i in range(N):
        for j in range(K):
            if j != base_idx: z = base.copy(); z[i] = j; S[i, j] = kl_eval(z, sx) - b0
    np.savez(f"{a.out}/surrogate.npz", S=S, ideal=ideal, huff=huff, code_h=code_h, n=n, keys=keys, names=names)
    print(f"surrogate {time.time()-t0:.0f}s", flush=True)

    for p in P: p.requires_grad_(True)
    for B in a.budgets:
        tag = f"B{B:.3f}"; rng = np.random.default_rng(0); torch.manual_seed(0)
        if not cost.min(1).sum() < B < cost.max(1).sum():
            raise ValueError("budget must be strictly inside the option range")
        zs = dp_solve(-S, cost, B); out = {"dp_surrogate": dict(kl=kl_eval(zs, held), z=zs.tolist(), **stats(zs))}
        print(tag, "DP-surrogate", {k: v for k, v in out["dp_surrogate"].items() if k != "z"}, flush=True)
        al = torch.tensor(-S / (np.abs(S).mean() + 1e-12), device=dev, dtype=torch.float64).clamp(-3, 3)
        al = retract(al, C, B); m = torch.zeros_like(al); v = torch.zeros_like(al); t0 = time.time()
        cands = {tuple(zs.tolist())}
        for t in range(1, a.steps + 1):
            tau = max(0.01, 0.01 ** (t / a.steps)); grad = torch.zeros_like(al); ls = []
            for _ in range(a.g):
                G = -torch.log(-torch.log(torch.rand_like(al).clamp(1e-12, 1 - 1e-12)))
                ah = (al + G) / tau; z = dp_solve(ah.cpu().numpy(), cost, B, 4000); assign(z)
                loss = kl(train[rng.integers(len(train))]); loss.backward(); ls.append(loss.item())
                dz = torch.zeros_like(al)
                with torch.no_grad():
                    for i in range(N):
                        g = P[i].grad.float()
                        for j in range(K): dz[i, j] = (g * (deq(i, j) - W0[i].float())).sum().double()
                        P[i].grad = None
                ph = torch.softmax(ah, 1); grad += ph * (dz - (ph * dz).sum(1, keepdim=True)) / tau / a.g
            nn = normal(al, C); grad -= (grad * nn).sum() / (nn * nn).sum().clamp_min(1e-300) * nn
            m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
            al = retract(al - a.lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-12), C, B)
            n2 = normal(al, C); m -= (m * n2).sum() / (n2 * n2).sum().clamp_min(1e-300) * n2
            if t % 10 == 0 or t == 1:
                viol = float((torch.softmax(al, 1) * C).sum() - B)
                print(f"{tag} step {t} tau {tau:.3f} KL {np.mean(ls):.4f} budget err {viol:.1e} {time.time()-t0:.0f}s", flush=True)
        z = dp_solve(torch.log_softmax(al, 1).cpu().numpy(), cost, B)
        out["rco"] = dict(kl=kl_eval(z, held), z=z.tolist(), **stats(z))
        print(tag, "RCO", {k: v for k, v in out["rco"].items() if k != "z"}, flush=True)
        for nm in ("dp_surrogate", "rco"):
            zz = out[nm]["z"]; print(tag, nm, {o: zz.count(j) for j, o in enumerate(names)})
            choice = {k: opts[zz[i]] for i, k in enumerate(keys)}
            if records is not None:
                choice = {k: records[k][o["name"]] for k, o in choice.items()}
            json.dump(choice, open(f"{a.out}/{tag}_{nm}.json", "w"), indent=1)
        res[tag] = out
    json.dump(dict(keys=keys, names=names, **res), open(f"{a.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
