"""Diagnostic: validation KL of (a) deterministic top-K of learned logits vs (b) noisy top-K (as in training), same windows."""
import sys, glob, numpy as np, torch
sys.path.insert(0, "scripts")
from weight_rco import read_arrays, pick, count_true
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
model, db, fr, K, nd = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
dev = "cuda"; torch.manual_seed(0)
load = lambda: AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).eval().requires_grad_(False)
teacher, student = load(), load().to(dev); student.config.use_cache = False
t_head = teacher.lm_head.weight.detach().to(dev).clone(); teacher.model.to("cpu"); s_head = student.lm_head.weight
mods = dict(student.named_modules()); store, A = [], []; tot = 0
for p in sorted(glob.glob(f"{db}/layers.*.npz")):
    _, blk, name = p.split("/")[-1][:-4].split(".", 2)
    par = mods[f"model.layers.{int(blk)}.{name}"].weight
    c, f, sc, ze, _ = read_arrays(p); ids = np.flatnonzero((c != f).ravel())
    s = torch.as_tensor(sc, device=dev).float().unsqueeze(-1) * .5; z = torch.as_tensor(ze, device=dev).float().unsqueeze(-1) * 2
    dec = lambda q: ((torch.as_tensor(q, device=dev).float().view(*sc.shape, 128) - z) * s).flatten().to(par.dtype)
    base = dec(c); ix = torch.as_tensor(ids.astype(np.int32), device=dev); alt = dec(f)[ix]
    sco = np.load(f"{fr}/{p.split('/')[-1][:-4]}.npy").ravel()[ids]
    A.append(torch.as_tensor(sco, device=dev)); store.append((par, base, ix, alt, slice(tot, tot + len(ids)))); tot += len(ids)
a = torch.cat(A); del A
print("eligible", tot, "logit quantiles (0,.5,.99,.999,1):", [round(float(torch.quantile(a[::1000], q)), 3) for q in (0, .5, .99, .999, 1)], flush=True)
tok = AutoTokenizer.from_pretrained(model); ids_ = tok("\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")["text"]), return_tensors="pt").input_ids
val = ids_[:, :16 * 2048].split(2048, 1)[:int(sys.argv[6]) if len(sys.argv) > 6 else 4]
@torch.no_grad()
def assign(m):
    for par, base, ix, alt, sl in store:
        fl = par.view(-1); fl.copy_(base); fl[ix] = torch.where(m[sl], alt, base[ix])
@torch.no_grad()
def kl(x):
    x = x.to(dev); teacher.model.to(dev); ht = teacher.model(x).last_hidden_state[0, :-1].clone(); teacher.model.to("cpu")
    hs = student.model(x).last_hidden_state[0, :-1]; tot_ = 0.
    for i in range(0, len(hs), 512):
        t = (ht[i:i+512] @ t_head.T).float().log_softmax(-1); y = (hs[i:i+512] @ s_head.T).float().log_softmax(-1); tot_ += (t.exp() * (t - y)).sum().item()
    return tot_ / len(hs)
ev = lambda m: (assign(m), float(np.mean([kl(x) for x in val])))[1]
print("deterministic top-K  KL", ev(pick(a, K)), flush=True)
for i in range(nd):
    noisy = torch.rand_like(a).clamp_(1e-7, 1 - 1e-7).logit_().add_(a); m = pick(noisy, K); del noisy
    dm = pick(a, K); print(f"noisy draw {i}: KL {ev(m):.4f}  overlap with deterministic {count_true(m & dm)/K:.3f}", flush=True)
