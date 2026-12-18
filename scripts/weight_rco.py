"""Binary RCO over individual eligible weights on a fixed nested trajectory."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint


CH = 1 << 26   # elements per chunk: keeps reductions over ~5e8 logits from allocating full-size temporaries


@torch.no_grad()
def count_gt(a, thr):
    return sum(int(torch.count_nonzero(a[i:i+CH] > thr)) for i in range(0, a.numel(), CH))


@torch.no_grad()
def count_true(m):
    return sum(int(torch.count_nonzero(m[i:i+CH])) for i in range(0, m.numel(), CH))


@torch.no_grad()
def sig_sum(a, t=0.):
    return sum(float((a[i:i+CH] + t).sigmoid().sum(dtype=torch.float64)) for i in range(0, a.numel(), CH))


@torch.no_grad()
def retract(a, k):
    # All variables are equally priced. Find the common logit offset.
    if not 0 < k < a.numel():
        raise ValueError("K must be inside the eligible set")
    center = math.log(k / (a.numel() - k))
    lo, hi = center - a.max().item(), center - a.min().item()
    for _ in range(40):
        t = (lo + hi) * 0.5
        below = sig_sum(a, float(t)) < k
        lo, hi = (t, hi) if below else (lo, t)
    a.add_((lo+hi)*0.5)


@torch.no_grad()
def project(x, a):
    num = den = 0.
    for i in range(0, a.numel(), CH):
        p = a[i:i+CH].sigmoid(); n = p * (1-p)
        num += float((x[i:i+CH]*n).sum(dtype=torch.float64)); den += float(n.square().sum(dtype=torch.float64))
    c = num / max(den, 1e-30)
    for i in range(0, a.numel(), CH):
        p = a[i:i+CH].sigmoid(); x[i:i+CH].sub_(p * (1-p) * c)


@torch.no_grad()
def pick(a, k):
    # exact top-k without torch.topk's O(n) sort workspace (n ~ 5e8 here): bisect a threshold, then break ties exactly
    lo, hi = a.min().item(), a.max().item()
    for _ in range(64):
        mid = (lo + hi) / 2
        if mid <= lo or mid >= hi:
            break
        if count_gt(a, mid) > k:
            lo = mid
        else:
            hi = mid
    mask = a > hi
    r = k - count_true(mask)
    if r > 0:
        band = ((a > lo) & ~mask).nonzero().squeeze(1)
        take = torch.topk(a[band], r).indices
        mask[band[take]] = True
    return mask


def check():
    torch.manual_seed(0)
    a = torch.randn(4096)
    retract(a, 71)
    assert abs(a.sigmoid().sum().item()-71) < 1e-3
    g = torch.randn_like(a)
    project(g, a)
    p = a.sigmoid()
    assert abs((p*(1-p)*g).sum().item()) < 1e-4
    assert pick(a,71).sum().item() == 71
    assert set(pick(a,71).nonzero().squeeze(1).tolist()) == set(torch.topk(a,71).indices.tolist())
    print("binary constraint checks passed")


def read_arrays(path):
    with np.load(path) as d:
        assert int(d["bits"]) == 4 and int(d["zero_bits"]) == 3
        c, f = d["coarse"], d["fine"]
        m = np.unpackbits(d["refine"],count=c.size).reshape(c.shape).astype(bool)
        assert np.array_equal(np.where(m, f, c), d["codes"])
        assert not (c % 2).any() and np.all((f != c) == (f % 2 == 1))
        assert np.isfinite(d["gain_fp32"]).all()
        return c, f, d["scale"], d["zero"], d["gain_fp32"]


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    device = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    paths = sorted(args.db.glob("layers.*.npz"))
    assert len(paths) == 112
    args.out.mkdir(parents=True,exist_ok=False)
    k = args.k
    def load_model():
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
        model.config.use_cache = False
        return model.eval().requires_grad_(False).to(device)
    teacher, student = load_model(), load_model()
    # memory: teacher body lives on the CPU between calls; the student uses activation checkpointing (no dropout in Llama)
    t_head = teacher.lm_head.weight.detach().clone()
    teacher.model.to("cpu")
    student.train(); student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mods = dict(student.named_modules())
    store, init, recorded = [], [], []
    total = 0
    for path in paths:
        _, block, name = path.stem.split(".",2)
        par = mods[f"model.layers.{int(block)}.{name}"].weight
        c, f, scale, zero, gain = read_arrays(path)
        assert c.shape == tuple(par.shape) and c.shape[1] == scale.shape[1]*128
        ids = np.flatnonzero((c != f).ravel())
        if args.score_actual:
            with np.load(path) as d:
                selected = np.unpackbits(d['refine'],count=c.size)[ids].astype(bool)
            recorded.append(torch.as_tensor(selected,device=device))
        if args.prev:
            prev = np.load(args.prev / (path.stem+'.npy'), mmap_mode='r')
            assert prev.shape == c.shape
            values = np.array(prev.ravel()[ids],dtype=np.float32)
            # New candidates get the previous mean eligible logit.
            values[~np.isfinite(values)] = 0.
        elif args.init == "gain":
            values = np.log(gain.ravel()[ids].clip(min=1e-20))
        else:
            values = rng.normal(0,0.01,len(ids)).astype(np.float32)
        init.append(torch.as_tensor(values, device=device, dtype=torch.float32))
        ix = torch.as_tensor(ids.astype(np.int32),device=device)
        s = torch.as_tensor(scale, device=device).float().unsqueeze(-1)*0.5
        z = torch.as_tensor(zero, device=device).float().unsqueeze(-1)*2
        def decode(q):
            return ((torch.as_tensor(q,device=device).float().view(*scale.shape,128)-z)*s).flatten().to(par.dtype)
        base = decode(c)
        alt = decode(f)[ix]
        store.append((par, base, ix, alt, None, slice(total,total+len(ids))))
        total += len(ids)
        par.requires_grad_(True)
    a = torch.cat(init)
    del init
    if args.init == 'gain' and not args.prev:
        a.sub_(a.mean()).div_(a.std().clamp_min(1e-8))
    if not args.score_actual:
        retract(a,k)
        print("eligible",total,"K",k,"soft count",sig_sum(a),flush=True)
    train = [x[0] for x in torch.load(args.calib,map_location='cpu',weights_only=True)][:112]
    assert len(train) == 112
    tok = AutoTokenizer.from_pretrained(args.model)
    val = load_dataset("wikitext","wikitext-2-raw-v1",split="validation")
    ids = tok("\n\n".join(val["text"]),return_tensors="pt").input_ids
    valid = ids[:,:16*2048].split(2048,1)
    assert len(valid) == 16

    @torch.no_grad()
    def assign(mask):
        for par,base,ix,alt,delta,sl in store:
            flat = par.view(-1)
            flat.copy_(base)
            flat[ix] = torch.where(mask[sl],alt,base[ix])

    s_head = student.lm_head.weight
    def chunk_kl(hs, ht):
        with torch.no_grad():
            t = (ht @ t_head.T).float().log_softmax(-1)
        y = (hs @ s_head.T).float().log_softmax(-1)
        return (t.exp()*(t-y)).sum()

    def kl(x):
        x = x.to(device)
        with torch.no_grad():
            teacher.model.to(device)
            ht = teacher.model(x).last_hidden_state[0,:-1].clone()
            teacher.model.to("cpu")
        hs = student.model(x).last_hidden_state[0,:-1]
        tot = 0.
        for i in range(0, len(hs), 512):
            tot = tot + torch.utils.checkpoint.checkpoint(chunk_kl, hs[i:i+512], ht[i:i+512], use_reentrant=False)
        return tot / len(hs)

    @torch.no_grad()
    def evaluate(mask):
        assign(mask)
        return float(np.mean([kl(x).item() for x in valid]))

    if args.score_actual:
        hard = torch.cat(recorded)
        info = dict(actual_kl=evaluate(hard), effective=count_true(hard),eligible=total)
        print(info)
        (args.out/'actual.json').write_text(json.dumps(info))
        return

    # For the untrained random and gain controls use --steps 0.
    m,v = torch.zeros_like(a),torch.zeros_like(a)
    start = evaluate(pick(a,k))
    print("initial validation KL",start,flush=True)
    for step in range(1,args.steps+1):
        tau = max(0.3, 0.3**(step/args.steps))
        grad = torch.zeros_like(a)
        loss_sum = 0.
        for _ in range(args.g):
            noisy = torch.rand_like(a).clamp_(1e-7,1-1e-7).logit_().add_(a)  # logistic noise = difference of two Gumbels
            assign(pick(noisy,k))
            soft = noisy.div_(tau).sigmoid_()
            loss = kl(train[rng.integers(len(train))])
            loss.backward()
            loss_sum += loss.item()/args.g
            for par,base,ix,alt,delta,sl in store:
                prob = soft[sl]
                d = par.grad.flatten()[ix].float()*(alt.float() - base[ix].float())
                grad[sl].add_(d*prob*(1-prob)/(args.g*tau))
                par.grad = None
            del soft, noisy, loss
        project(grad,a)
        m.lerp_(grad,0.1)
        v.mul_(0.999).addcmul_(grad,grad,value=0.001)
        scale = args.lr*math.sqrt(1-0.999**step)/(1-0.9**step)
        a.addcdiv_(m,v.sqrt().add_(args.eps),value=-scale)
        retract(a,k)
        project(m,a)
        if step == 1 or step % 10 == 0 or step == args.steps:
            assert torch.isfinite(a).all() and math.isfinite(loss_sum)
            print(step,"train KL",loss_sum,"soft_count",sig_sum(a),
                  "peak GB",torch.cuda.max_memory_allocated()/1e9,flush=True)
    hard = pick(a,k)
    assert count_true(hard) == k
    final = evaluate(hard)
    avg = a.mean()
    for path,(_,_,ix,_,_,sl) in zip(paths,store):
        c,f,s,z,_ = read_arrays(path)
        indices = ix.cpu().numpy()
        mask = np.zeros(c.size,dtype=bool)
        mask[indices] = hard[sl].cpu().numpy()
        mask = mask.reshape(c.shape)
        scores = np.full(c.size,np.nan,dtype=np.float32)
        scores[indices] = (a[sl]-avg).cpu().numpy()
        np.save(args.out/(path.stem+'.npy'),scores.reshape(c.shape))
        np.savez_compressed(args.out/path.name,codes=np.where(mask,f,c),scale=s,zero=z,
                            bits=4,zero_bits=3,refine=np.packbits(mask),free=np.packbits(f==c))
    info = dict(k=k,eligible=total,initial_kl=start,final_kl=final,
                peak_gb=torch.cuda.max_memory_allocated()/1e9, args=vars(args))
    (args.out/'search.json').write_text(json.dumps(info,default=str,indent=2))
    print("final validation KL",final,flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score_actual",action="store_true")
    ap.add_argument("--check", action="store_true")
    for name in ("db","calib","out","prev"):
        ap.add_argument("--"+name,type=Path)
    ap.add_argument("--model")
    ap.add_argument("--k",type=int)
    ap.add_argument("--init",choices=["random","gain"],default="random")
    ap.add_argument("--steps",type=int,default=50)
    ap.add_argument("--g",type=int,default=2)
    ap.add_argument("--lr",type=float,default=0.1)
    ap.add_argument("--eps",type=float,default=1e-12)
    ap.add_argument("--seed",type=int,default=0)
    a = ap.parse_args()
    if a.check:
        check()
    else:
        assert (a.score_actual or a.k) and a.model and a.db and a.calib and a.out
        run(a)
