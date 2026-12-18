"""GPU gate: analytic dKL/dm_i = (dKL/dW_i)*delta_i (what weight_rco.py uses) vs central finite differences, fp32,
through the same chunked/checkpointed KL and activation checkpointing. m is the continuous interpolation W = base + m*delta."""
import sys, torch, numpy as np
from transformers import AutoModelForCausalLM
dev = "cuda"; torch.manual_seed(0)
path = sys.argv[1]
load = lambda: AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float64).eval().requires_grad_(False).to(dev)
teacher, student = load(), load()
student.config.use_cache = False; student.train(); student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
s_head, t_head = student.lm_head.weight, teacher.lm_head.weight
# push the student off the teacher (KL ~ 0 is a degenerate point for a gradient test): relative noise on every block weight
for n_, p_ in student.model.layers.named_parameters():
    if p_.dim() == 2: p_.data.add_(torch.randn_like(p_) * p_.std() * 0.3)
x = torch.randint(100, 20000, (1, 512), device=dev)
with torch.no_grad(): ht = teacher.model(x).last_hidden_state[0, :-1]
def chunk_kl(hs, ht):
    with torch.no_grad(): t = (ht @ t_head.T).double().log_softmax(-1)
    y = (hs @ s_head.T).double().log_softmax(-1)
    return (t.exp() * (t - y)).sum()
def kl():
    hs = student.model(x).last_hidden_state[0, :-1]; tot = 0.
    for i in range(0, len(hs), 128): tot = tot + torch.utils.checkpoint.checkpoint(chunk_kl, hs[i:i+128], ht[i:i+128], use_reentrant=False)
    return tot / len(hs)
ok = True
for name in ["layers.3.mlp.down_proj", "layers.9.self_attn.q_proj", "layers.14.self_attn.v_proj"]:
    par = dict(student.model.named_parameters())[name + ".weight"]; par.requires_grad_(True)
    base = par.data.clone(); n = base.numel()
    ids = torch.randperm(n, device=dev)[:6]
    delta = torch.randn(6, device=dev) * base.abs().mean() * 20
    # perturb the model off the teacher so the gradient is not ~0
    m = torch.full((6,), 0.5, device=dev)
    def setm(mv): w = base.clone().view(-1); w[ids] = w[ids] + mv * delta; par.data.copy_(w.view_as(base))
    setm(m); par.grad = None; kl().backward()
    ana = (par.grad.flatten()[ids] * delta).cpu()
    fd = []
    for i in range(6):
        e = float(__import__('os').environ.get('FD_EPS','1e-2')); mp, mm = m.clone(), m.clone(); mp[i] += e; mm[i] -= e
        with torch.no_grad(): setm(mp); a = kl().item(); setm(mm); b = kl().item()
        fd.append((a - b) / (2 * e))
    fd = torch.tensor(fd); par.data.copy_(base); par.requires_grad_(False)
    rel = ((ana - fd).abs().max() / fd.abs().max()).item()   # error relative to the largest entry (tiny entries are dominated by absolute error)
    print(name, "analytic", ana.numpy().round(8), "FD", fd.numpy().round(8), "max abs err / max|g|", f"{rel:.3g}", "nonzero" if ana.abs().max() > 0 else "ZERO GRAD")
    ok &= rel < 0.02 and ana.abs().max() > 0
print("GRADIENT GATE", "PASSED" if ok else "FAILED")
