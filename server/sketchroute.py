"""SketchRoute MoE runtime: Muse Glimmer with each FFN split into an always-on core + 4 experts.

    model, tok = load("/marimo/moe/muse-glimmer-sketchroute")
    set_routing(model, preset="experts-top3")

Routing modes
  experts : real sparse dispatch; each expert only sees the tokens routed to it (k = 0..4)
  neurons : per-neuron selection, computed with a mask (exact quality numbers, no speed-up)
"""
import glob, json, os
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file

H, N, CORE, EXPERT, K = 6656, 19968, 2632, 4334, 4
SIZES = [CORE] + [EXPERT] * K


class Group(nn.Module):
    def __init__(self, n, dtype):
        super().__init__()
        self.gate_proj = nn.Linear(H, n, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(H, n, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(n, H, bias=False, dtype=dtype)

    def act(self, x):
        return F.silu(self.gate_proj(x)) * self.up_proj(x)


class SketchRouteMLP(nn.Module):
    def __init__(self, rank, tail, dtype=torch.bfloat16):
        super().__init__()
        self.core = Group(CORE, dtype)
        self.experts = nn.ModuleList(Group(EXPERT, dtype) for _ in range(K))
        p = lambda *s, t=dtype: nn.Parameter(torch.empty(*s, dtype=t), requires_grad=False)
        self.router_in = p(rank, H, t=torch.float32)     # whitened low-rank projection
        self.router_out = p(2 * N, rank)                 # sketched gate rows, then up rows
        self.resvar = p(2 * N, t=torch.float32)          # router error variance per pre-activation
        self.mean_act = p(N, t=torch.float32)            # replaces a skipped neuron
        self.down_norm = p(N, t=torch.float32)
        self.bias = p(H, t=torch.float32)                # down @ mean_act
        self.tail_in = p(tail, N)                        # U.T @ down  (soft tail)
        self.tail_out = p(H, tail)                       # U
        self.mode, self.k, self.eps, self.unc, self.use_tail = "experts", 3, 0.0, 0.3, True
        self.stat = [0.0, 0]
        self.count = True      # usage statistics cost a GPU sync per layer
        self.force = None      # bool per token: run the whole FFN regardless of the router

    def estimate(self, x, exact_gate=None):
        y = (x.float() @ self.router_in.T) @ self.router_out.float().T
        g, u = y[:, :N], y[:, N:]
        vg, vu = self.resvar[:N], self.resvar[N:]
        if exact_gate is not None:
            g, vg = exact_gate, 0
        sg = F.silu(g)
        ahat = sg * u
        e2 = (ahat - self.mean_act) ** 2 + self.unc * (sg ** 2 * vu + u ** 2 * vg + vg * vu)
        return ahat, e2 * self.down_norm ** 2

    def tail(self, rest):
        rest = rest.to(self.tail_in.dtype)
        return ((rest @ self.tail_in.T) @ self.tail_out.T).float()

    def forward(self, hidden):
        shape = hidden.shape
        x = hidden.reshape(-1, H)
        return (self.fwd_experts(x) if self.mode == "experts" else self.fwd_neurons(x)).reshape(shape)

    def fwd_experts(self, x):
        T = len(x)
        full = self.k >= K and not self.eps
        if full:
            chosen = torch.ones(T, K, dtype=torch.bool, device=x.device)
        else:
            ahat, e2 = self.estimate(x)
            es = torch.stack([c.sum(1) for c in e2.split(SIZES, 1)[1:]], 1)
            chosen = torch.zeros_like(es, dtype=torch.bool)
            if self.eps:
                top, idx = es.sort(1, descending=True)
                core_e = e2[:, :CORE].sum(1, keepdim=True)
                have = core_e + torch.cat([torch.zeros_like(core_e), top.cumsum(1)[:, :-1]], 1)
                chosen.scatter_(1, idx, have < (1 - self.eps) * (core_e + es.sum(1, keepdim=True)))
            else:
                chosen.scatter_(1, es.topk(self.k, 1).indices, True)
        if self.force is not None:
            chosen = chosen | self.force[:, None]
        if self.count:
            self.stat[0] += chosen.sum().item()
            self.stat[1] += T

        out = self.bias + self.core.down_proj(self.core.act(x) - self.mean_act[:CORE].to(x.dtype)).float()
        start = CORE
        for e, expert in enumerate(self.experts):
            idx = chosen[:, e].nonzero().squeeze(1)
            if len(idx):
                a = expert.act(x[idx]) - self.mean_act[start:start + EXPERT].to(x.dtype)
                out.index_add_(0, idx, expert.down_proj(a).float())
            start += EXPERT
        if self.use_tail and not full:
            skipped = torch.cat([torch.zeros(T, CORE, dtype=torch.bool, device=x.device),
                                 (~chosen).repeat_interleave(EXPERT, 1)], 1)
            out = out + self.tail(torch.where(skipped, ahat - self.mean_act, 0.0))
        return out.to(x.dtype)

    def fwd_neurons(self, x):
        groups = [self.core, *self.experts]
        gate = torch.cat([g.gate_proj(x) for g in groups], 1)
        a = F.silu(gate) * torch.cat([g.up_proj(x) for g in groups], 1)
        if self.eps:
            _, e2 = self.estimate(x, exact_gate=gate.float())
            top, idx = e2.sort(1, descending=True)
            need = (top.cumsum(1) < (1 - self.eps) * e2.sum(1, keepdim=True)).sum(1) + 1
            keep = torch.zeros_like(e2, dtype=torch.bool)
            keep.scatter_(1, idx, torch.arange(N, device=x.device)[None] < need[:, None])
        else:
            keep = torch.ones_like(a, dtype=torch.bool)
        if self.force is not None:
            keep = keep | self.force[:, None]
        if self.count:
            self.stat[0] += keep.sum().item() / N
            self.stat[1] += len(x)
        a = torch.where(keep, a, self.mean_act.to(a.dtype)) - self.mean_act.to(a.dtype)
        parts = a.split(SIZES, 1)
        return (self.bias + sum(g.down_proj(p).float() for g, p in zip(groups, parts))).to(x.dtype)


def mlps(model):
    return [l.mlp for l in model.model.language_model.layers]


def set_routing(model, preset=None, mode=None, k=None, eps=None, unc=None, tail=None):
    """Presets come from routing.json (per-layer settings tuned on held-out text)."""
    layers = mlps(model)
    if preset:
        cfg = json.load(open(os.path.join(model.sketchroute_dir, "routing.json")))[preset]
        mode, k, eps, unc, tail = (cfg.get(n) for n in ("mode", "k", "eps", "unc", "tail"))
    for i, m in enumerate(layers):
        if mode is not None:
            m.mode = mode
        if k is not None:
            m.k = k
        if eps is not None:
            m.eps = eps[i] if isinstance(eps, list) else eps
        if unc is not None:
            m.unc = unc
        if tail is not None:
            m.use_tail = tail
        m.stat = [0.0, 0]


def load(path, device="cuda"):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
    meta = json.load(open(os.path.join(path, "sketchroute.json")))
    cfg = AutoConfig.from_pretrained(path)
    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(cfg, attn_implementation="sdpa")
        for layer in model.model.language_model.layers:
            layer.mlp = SketchRouteMLP(meta["rank"], meta["tail"])
    state = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        state.update(load_file(f, device=device))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    model.to(device).eval().requires_grad_(False)
    from transformers import GenerationConfig
    model.generation_config = GenerationConfig.from_pretrained(path)   # from_config skips it: <|eot|> was missed
    model.sketchroute_dir = path
    return model, AutoTokenizer.from_pretrained(path)
