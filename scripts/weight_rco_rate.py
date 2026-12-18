"""Rate-aware binary RCO over individual nested-refinement decisions (arms B and D of the proposal).

mode b1   : all prices 1, budget B = K. Noisy sigmoid relaxed under the same budget as the hard forward (implicit-differentiation VJP).
mode huff : prices b_i = L_t(f_i) - L_t(c_i) from fixed per-tensor Huffman length tables (random feasible pilot), budget
            B = cap - F with an integer cap = Arm C's exact Huffman bits. Bucket rounding by price class.
All reductions are chunked (5e8 variables on a 24 GB card); Adam moments live on the CPU.
Reuses the candidate capture / replay of weight_rco.py (same dumps, same KL, same data).
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from weight_rco import read_arrays, CH, count_true
from rate import huffman_lengths

NCL = 16


def lengths_from_hist(h):
    L = huffman_lengths(np.asarray(h, dtype=np.int64) + 1)          # one pseudocount: every symbol has a code
    return np.array([L[i] for i in range(16)], dtype=np.int64)


def chunks(n):
    for i in range(0, n, CH):
        yield i, min(i + CH, n)


@torch.no_grad()
def bsum(s, b, lam, tau):
    """sum_i b_i sigmoid((s_i - lam b_i)/tau) in fp64."""
    tot = 0.
    for i, j in chunks(s.numel()):
        bb = b[i:j].float()
        tot += float((bb * torch.sigmoid((s[i:j] - lam * bb) / tau)).sum(dtype=torch.float64))
    return tot


@torch.no_grad()
def solve_lambda(s, b, B, tau, iters=50):
    """Scalar root of sum b p(lam) = B. f is strictly decreasing in lam (slope -sum b^2 p(1-p)/tau)."""
    lo, hi = -1., 1.
    while bsum(s, b, lo, tau) < B:
        lo *= 2
        if lo < -1e6: raise ArithmeticError("budget not attainable (low side)")
    while bsum(s, b, hi, tau) > B:
        hi *= 2
        if hi > 1e6: raise ArithmeticError("budget not attainable (high side)")
    for _ in range(iters):
        mid = (lo + hi) / 2
        if bsum(s, b, mid, tau) > B: lo = mid
        else: hi = mid
    return (lo + hi) / 2


@torch.no_grad()
def retract_b(a, b, B, iters=50):
    """Shift logits along b: a <- a + t b with sum b sigmoid(a + t b) = B (monotone in t)."""
    def f(t):
        tot = 0.
        for i, j in chunks(a.numel()):
            bb = b[i:j].float(); tot += float((bb * torch.sigmoid(a[i:j] + t * bb)).sum(dtype=torch.float64))
        return tot
    lo, hi = -1., 1.
    while f(lo) > B: lo *= 2
    while f(hi) < B: hi *= 2
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid) < B: lo = mid
        else: hi = mid
    t = (lo + hi) / 2
    for i, j in chunks(a.numel()): a[i:j].add_(b[i:j].float() * t)
    return t


@torch.no_grad()
def project_b(x, a, b):
    """x <- x - n <x,n>/<n,n>, n = b p (1-p)."""
    num = den = 0.
    for i, j in chunks(a.numel()):
        p = torch.sigmoid(a[i:j]); n = b[i:j].float() * p * (1 - p)
        num += float((x[i:j] * n).sum(dtype=torch.float64)); den += float(n.square().sum(dtype=torch.float64))
    c = num / max(den, 1e-30)
    for i, j in chunks(a.numel()):
        p = torch.sigmoid(a[i:j]); x[i:j].sub_(b[i:j].float() * p * (1 - p) * c)


@torch.no_grad()
def vjp_b(g, s, b, lam, tau, out, scale):
    """out += scale * d (g - b S1/S2), d = p(1-p)/tau, S1 = sum b d g, S2 = sum b^2 d (global over all tensors)."""
    S1 = S2 = 0.
    for i, j in chunks(s.numel()):
        bb = b[i:j].float(); p = torch.sigmoid((s[i:j] - lam * bb) / tau); d = p * (1 - p) / tau
        S1 += float((bb * d * g[i:j]).sum(dtype=torch.float64)); S2 += float((bb * bb * d).sum(dtype=torch.float64))
    if S2 < 1e-20: raise ArithmeticError("saturated budget: raise tau or check the cap")
    c = S1 / S2
    for i, j in chunks(s.numel()):
        bb = b[i:j].float(); p = torch.sigmoid((s[i:j] - lam * bb) / tau); d = p * (1 - p) / tau
        out[i:j].add_(scale * d * (g[i:j] - bb * c))


@torch.no_grad()
def select_b(s, b, lam, tau, B, neg_sum, iters=48):
    """Hard mask in original orientation. Per price class r=|b|: k_r = floor(sum of probabilities) largest scores.
    Negative prices are reversed (counted action = NOT refining). Returns (mask bool, left_bits, k per class)."""
    dev = s.device
    mass = torch.zeros(NCL, dtype=torch.float64, device=dev)
    for i, j in chunks(s.numel()):
        bb = b[i:j].float(); p = torch.sigmoid((s[i:j] - lam * bb) / tau)
        prob = torch.where(bb < 0, 1 - p, p); cost = bb.abs().long()
        mass.index_add_(0, cost, prob.double())
    mass = mass.cpu().numpy(); left = int(B) - int(neg_sum); k = np.zeros(NCL, dtype=np.int64)
    for r in range(1, NCL):
        k[r] = min(int(math.floor(mass[r])), left // r); left -= r * int(k[r])
    lo = torch.full((NCL,), -1e4, device=dev); hi = torch.full((NCL,), 1e4, device=dev)
    kt = torch.as_tensor(k, device=dev)
    for _ in range(iters):
        mid = (lo + hi) / 2; cnt = torch.zeros(NCL, dtype=torch.int64, device=dev)
        for i, j in chunks(s.numel()):
            bb = b[i:j]; sc = torch.where(bb < 0, -s[i:j], s[i:j]); cost = bb.abs().long()
            cnt.index_add_(0, cost, (sc > mid[cost]).long())
        over = cnt > kt
        lo = torch.where(over, mid, lo); hi = torch.where(over, hi, mid)
    mask = torch.empty(s.numel(), dtype=torch.bool, device=dev)
    got = torch.zeros(NCL, dtype=torch.int64, device=dev)
    for i, j in chunks(s.numel()):
        bb = b[i:j]; sc = torch.where(bb < 0, -s[i:j], s[i:j]); cost = bb.abs().long()
        h = sc > hi[cost]; h = torch.where(cost == 0, sc > 0, h)
        mask[i:j] = h; got.index_add_(0, cost, h.long())
    for r in range(1, NCL):                                   # exact ties: top up from the band (lo, hi]
        rem = int(k[r] - got[r].item())
        if rem > 0:
            cand = []
            for i, j in chunks(s.numel()):
                bb = b[i:j]; sc = torch.where(bb < 0, -s[i:j], s[i:j]); cost = bb.abs().long()
                ix = ((cost == r) & (sc > lo[r]) & ~mask[i:j]).nonzero().squeeze(1)
                cand.append(torch.stack([ix + i, ], 0).squeeze(0)); 
            cand = torch.cat(cand)
            sc = torch.where(b[cand] < 0, -s[cand], s[cand])
            mask[cand[torch.topk(sc, rem).indices]] = True
    for i, j in chunks(s.numel()):                            # back to original orientation
        mask[i:j] ^= (b[i:j] < 0)
    return mask, left, k


def cap_bits_from_dump(dirpath):
    """Exact integer Huffman bits of a nested dump: sum counts*len + 64 per tensor + 19 per group."""
    tot = 0; n = 0
    for p in sorted(Path(dirpath).glob("layers.*.npz")):
        with np.load(p) as d:
            h = np.bincount(d["codes"].ravel(), minlength=16).astype(np.int64); L = huffman_lengths(h)
            tot += int(sum(int(h[i]) * L[i] for i in L)) + 64 + 19 * d["scale"].size; n += d["codes"].size
    return tot, n


def run(args):
    import glob, torch.utils.checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    dev = "cuda"; torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    paths = sorted(Path(args.db).glob("layers.*.npz")); assert len(paths) == 112
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    def load_model():
        m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16); m.config.use_cache = False
        return m.eval().requires_grad_(False).to(dev)
    teacher, student = load_model(), load_model()
    t_head = teacher.lm_head.weight.detach().clone(); teacher.model.to("cpu")
    student.train(); student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mods = dict(student.named_modules())

    # ---- pass 1: candidates, prices, fixed cost F ------------------------------------------------------------
    pre = []; total = 0
    for p in paths:
        c, f, sc, ze, gain = read_arrays(p); ids = np.flatnonzero((c != f).ravel()); pre.append(len(ids)); total += len(ids)
    pilot_p = args.k / total
    store, bl, F, neg_sum, price_hist = [], [], 0, 0, np.zeros(33, dtype=np.int64); tot = 0
    for p, ne in zip(paths, pre):
        _, blk, name = p.stem.split(".", 2); par = mods[f"model.layers.{int(blk)}.{name}"].weight
        c, f, sc, ze, gain = read_arrays(p); ids = np.flatnonzero((c != f).ravel()); cf, ff = c.ravel()[ids], f.ravel()[ids]
        hc = np.bincount(c.ravel(), minlength=16).astype(np.int64)
        if args.mode == "huff":
            pil = rng.random(len(ids)) < pilot_p                                    # random feasible pilot, no sensitivity information
            hp = hc.copy(); np.subtract.at(hp, cf[pil], 1); np.add.at(hp, ff[pil], 1)
            L = lengths_from_hist(hp); F += int(hc @ L) + 19 * sc.size + 64
            b = (L[ff] - L[cf]).astype(np.int8)
        else:
            b = np.ones(len(ids), dtype=np.int8)
        neg_sum += int(b[b < 0].astype(np.int64).sum()); np.add.at(price_hist, b.astype(np.int64) + 16, 1)
        s = torch.as_tensor(sc, device=dev).float().unsqueeze(-1) * .5; z = torch.as_tensor(ze, device=dev).float().unsqueeze(-1) * 2
        dec = lambda q: ((torch.as_tensor(q, device=dev).float().view(*sc.shape, 128) - z) * s).flatten().to(par.dtype)
        base = dec(c); ix = torch.as_tensor(ids.astype(np.int32), device=dev); alt = dec(f)[ix]
        store.append((par, base, ix, alt, slice(tot, tot + len(ids)))); bl.append(torch.as_tensor(b, device=dev)); tot += len(ids); par.requires_grad_(True)
    b = torch.cat(bl); del bl
    if args.mode == "huff":
        cap, n_w = cap_bits_from_dump(args.cap_dir); B = cap - F
    else:
        cap, n_w, B = None, None, args.k
    pos, neg = int(b[b > 0].long().sum()), int(b[b < 0].long().sum())
    print(f"eligible {total}  mode {args.mode}  cap {cap}  F {F}  B {B}  sum(max(b,0)) {pos}  sum(min(b,0)) {neg}", flush=True)
    print("price histogram (price: count)", {int(i) - 16: int(c) for i, c in enumerate(price_hist) if c}, flush=True)
    assert neg < B < pos, "budget outside the interior of the attainable range"
    a = torch.empty(total, device=dev); a.normal_(0, 0.01)
    retract_b(a, b, B); print("init budget residual", bsum(a, b, 0., 1.) - B, flush=True)

    train = [x[0] for x in torch.load(args.calib, map_location="cpu", weights_only=True)][:112]
    tok = AutoTokenizer.from_pretrained(args.model)
    val = tok("\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")["text"]), return_tensors="pt").input_ids[:, :16 * 2048].split(2048, 1)
    s_head = student.lm_head.weight

    @torch.no_grad()
    def assign(mask):
        for par, base, ix, alt, sl in store:
            fl = par.view(-1); fl.copy_(base); fl[ix] = torch.where(mask[sl], alt, base[ix])
    def chunk_kl(hs, ht):
        with torch.no_grad(): t = (ht @ t_head.T).float().log_softmax(-1)
        y = (hs @ s_head.T).float().log_softmax(-1); return (t.exp() * (t - y)).sum()
    def kl(x):
        x = x.to(dev)
        with torch.no_grad():
            teacher.model.to(dev); ht = teacher.model(x).last_hidden_state[0, :-1].clone(); teacher.model.to("cpu")
        hs = student.model(x).last_hidden_state[0, :-1]; tot_ = 0.
        for i in range(0, len(hs), 512): tot_ = tot_ + torch.utils.checkpoint.checkpoint(chunk_kl, hs[i:i+512], ht[i:i+512], use_reentrant=False)
        return tot_ / len(hs)
    @torch.no_grad()
    def evaluate(mask):
        assign(mask); return float(np.mean([kl(x).item() for x in val]))
    def hard_det():
        lam = solve_lambda(a, b, B, args.tau_dec)
        return select_b(a, b, lam, args.tau_dec, B, neg_sum)
    def used_bits(mask): return sum(int((b[i:j].long() * mask[i:j]).sum()) for i, j in chunks(total))

    m_cpu = torch.zeros(total, pin_memory=True); v_cpu = torch.zeros(total, pin_memory=True)
    mk, left0, k0 = hard_det(); start = evaluate(mk); del mk
    print("initial validation KL (deterministic)", start, "slack bits", left0, flush=True)
    s_buf = torch.empty(total, device=dev); gbuf = torch.empty(total, device=dev); grad = torch.empty(total, device=dev)
    log = []
    for step in range(1, args.steps + 1):
        tau = max(0.3, 0.3 ** (step / args.steps)); grad.zero_(); lsum = 0.; t0 = time.time()
        for _ in range(args.g):
            s_buf.copy_(torch.rand_like(a).clamp_(1e-7, 1 - 1e-7).logit_()); s_buf.add_(a)
            lam = solve_lambda(s_buf, b, B, tau)
            mask, left, kcls = select_b(s_buf, b, lam, tau, B, neg_sum); assign(mask); del mask
            loss = kl(train[rng.integers(len(train))]); loss.backward(); lsum += loss.item() / args.g
            for par, base, ix, alt, sl in store:
                gbuf[sl] = par.grad.flatten()[ix].float() * (alt.float() - base[ix].float()); par.grad = None
            vjp_b(gbuf, s_buf, b, lam, tau, grad, 1.0 / args.g); del loss
        project_b(grad, a, b)
        scale = args.lr * math.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step)
        for i, j in chunks(total):                                   # Adam with CPU-resident moments
            gm = grad[i:j]; mc = m_cpu[i:j].to(dev, non_blocking=True); vc = v_cpu[i:j].to(dev, non_blocking=True)
            mc.lerp_(gm, 0.1); vc.mul_(0.999).addcmul_(gm, gm, value=0.001)
            a[i:j].addcdiv_(mc, vc.sqrt().add_(args.eps), value=-scale); m_cpu[i:j].copy_(mc); v_cpu[i:j].copy_(vc)
        retract_b(a, b, B)
        num = den = 0.                                               # transport the first moment into the new tangent space
        for i, j in chunks(total):
            p_ = torch.sigmoid(a[i:j]); n_ = b[i:j].float() * p_ * (1 - p_); mc = m_cpu[i:j].to(dev)
            num += float((mc * n_).sum(dtype=torch.float64)); den += float(n_.square().sum(dtype=torch.float64))
        cc = num / max(den, 1e-30)
        for i, j in chunks(total):
            p_ = torch.sigmoid(a[i:j]); n_ = b[i:j].float() * p_ * (1 - p_); m_cpu[i:j].copy_(m_cpu[i:j].to(dev) - n_ * cc)
        if step == 1 or step % 5 == 0 or step == args.steps:
            r = bsum(a, b, 0., 1.) - B
            assert math.isfinite(lsum) and torch.isfinite(a[::1000]).all()
            print(step, "train KL", round(lsum, 4), "soft budget residual", round(r, 3), "slack", left, "k_r", {int(i): int(x) for i, x in enumerate(kcls) if x},
                  "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), f"{time.time()-t0:.0f}s/step", flush=True)
    # ---- final deterministic decode, checks, dump ------------------------------------------------------------
    hard, left, kcls = hard_det(); final = evaluate(hard); eff = count_true(hard)
    used = used_bits(hard)
    if args.mode == "huff":
        assert F + used <= cap, ("fixed-table cost exceeds the cap", F + used, cap)
    print("final validation KL", final, "requested refinements", eff, "bits used", used, "of budget", B, "slack", left, flush=True)
    avg = a.mean()
    for path, (_, _, ix, _, sl) in zip(paths, store):
        c, f, sc, ze, _ = read_arrays(path); idx = ix.cpu().numpy()
        mk = np.zeros(c.size, dtype=bool); mk[idx] = hard[sl].cpu().numpy(); mk = mk.reshape(c.shape)
        scr = np.full(c.size, np.nan, dtype=np.float32); scr[idx] = (a[sl] - avg).cpu().numpy(); np.save(out / (path.stem + ".npy"), scr.reshape(c.shape))
        np.savez_compressed(out / path.name, codes=np.where(mk, f, c), scale=sc, zero=ze, bits=4, zero_bits=3, refine=np.packbits(mk), free=np.packbits(f == c))
    info = dict(mode=args.mode, eligible=total, requested=eff, initial_kl=start, final_kl=final, cap=cap, F=F, B=B, used_bits=used, slack_bits=left,
                k_per_price=[int(x) for x in kcls], peak_gb=torch.cuda.max_memory_allocated() / 1e9, args=vars(args))
    (out / "search.json").write_text(json.dumps(info, default=str, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model"); ap.add_argument("--calib"); ap.add_argument("--db"); ap.add_argument("--out"); ap.add_argument("--cap_dir")
    ap.add_argument("--mode", choices=["b1", "huff"], default="huff")
    ap.add_argument("--k", type=int, required=True, help="refinement count of the Arm C reference (b1 budget, pilot density)")
    ap.add_argument("--steps", type=int, default=50); ap.add_argument("--g", type=int, default=2); ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=1e-12); ap.add_argument("--tau_dec", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    a_ = ap.parse_args()
    assert a_.mode == "b1" or a_.cap_dir
    run(a_)
