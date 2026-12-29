"""Shared loader for the Muse Glimmer MoE experiments: model + LoRA, data, metrics."""
import struct, glob, os, json, random
import numpy as np
import torch, torch.nn.functional as F

ROOT = os.environ.get("D2MOE_ROOT", "/marimo/moe")
DEV = "cuda"


def read_gguf(path):
    """Minimal GGUF reader: (metadata, {name: tensor}). F32/F16/BF16 only."""
    f = open(path, "rb")
    u = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]
    s = lambda: f.read(u("Q")).decode()
    fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, n = u("I"), u("Q")
            return [val(et) for _ in range(n)]
        return u(fmts[t])

    assert f.read(4) == b"GGUF"
    u("I")
    nt, nk = u("Q"), u("Q")
    meta = {}
    for _ in range(nk):
        k = s()
        meta[k] = val(u("I"))
    infos = []
    for _ in range(nt):
        name = s()
        nd = u("I")
        shape = [u("Q") for _ in range(nd)]
        infos.append((name, shape, u("I"), u("Q")))
    align = meta.get("general.alignment", 32)
    base = (f.tell() + align - 1) // align * align
    out = {}
    for name, shape, typ, off in infos:
        f.seek(base + off)
        dt = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}[typ]
        n = int(np.prod(shape))
        buf = bytearray(f.read(n * (4 if typ == 0 else 2)))
        out[name] = torch.frombuffer(buf, dtype=dt).reshape(shape[::-1])
    return meta, out


LORA_MAP = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "attn_gate": "self_attn.gate_proj",
    "ffn_up": "mlp.up_proj", "ffn_gate": "mlp.gate_proj", "ffn_down": "mlp.down_proj",
}


def apply_lora(tm):
    meta, t = read_gguf(glob.glob(f"{ROOT}/lora/*.gguf")[0])
    alpha = meta.get("adapter.lora.alpha")
    done, skipped = 0, []
    for name in [k for k in t if k.endswith(".lora_a")]:
        A, B = t[name].float(), t[name.replace(".lora_a", ".lora_b")].float()
        key = name[: -len(".weight.lora_a")]
        if key.startswith("blk."):
            _, n, mod = key.split(".")
            if mod not in LORA_MAP:
                skipped.append(name)
                continue
            W = tm.get_submodule(f"layers.{n}.{LORA_MAP[mod]}").weight
        elif key == "token_embd":
            W = tm.embed_tokens.weight
        elif key == "output":
            W = tm._lm_head.weight
        else:
            skipped.append(name)
            continue
        A, B = A.to(W.device), B.to(W.device)
        scale = (alpha / A.shape[0]) if alpha else 1.0
        if key == "token_embd":
            # embedding adapter is stored as A=(vocab, r), B=(hidden, r)
            delta = scale * (A @ B.T)
        else:
            delta = scale * (B @ A)
        if key.endswith("ffn_down") or key == "token_embd":
            v = delta.norm() / W.detach().float().norm()
            if key in ("token_embd", "blk.20.ffn_down"):
                print(key, "A", tuple(A.shape), "B", tuple(B.shape), "relative delta", float(v), flush=True)
        assert delta.shape == W.shape, (name, delta.shape, W.shape)
        W.data += delta.to(W.dtype)
        done += 1
    print(f"LoRA applied to {done} tensors, alpha={alpha}, skipped={skipped}", flush=True)
    assert not skipped


def load():
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    m = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16,
                                                    device_map="cpu", attn_implementation="sdpa")
    lm = m.model.language_model
    head = m.lm_head
    lm.to(DEV).eval()
    head.to(DEV).eval()
    lm._lm_head = head
    del m
    apply_lora(lm)
    del lm._lm_head
    for p in list(lm.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
    return lm, head, tok


def build_data(tok, chunk=2048):
    """Disjoint calibration and test chunks: English wiki, Russian wiki, Python code."""
    path = f"{ROOT}/data.pt"
    if os.path.exists(path):
        return torch.load(path)
    from datasets import load_dataset
    import sysconfig

    def wiki(cfg):
        ds = load_dataset("wikimedia/wikipedia", cfg, split="train", streaming=True)
        for r in ds:
            yield r["text"]

    def code():
        files = sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/**/*.py", recursive=True))
        random.Random(0).shuffle(files)
        for p in files:
            yield open(p, errors="ignore").read()

    def chunks(it, n):
        out, buf = [], []
        for text in it:
            buf += tok(text, add_special_tokens=False).input_ids
            while len(buf) >= chunk - 1 and len(out) < n:
                out.append([tok.bos_token_id] + buf[: chunk - 1])
                buf = []  # next chunk starts from a fresh document
            if len(out) >= n:
                return out

    calib, test = [], {}
    for name, it, nc, nt in [("en", wiki("20231101.en"), 48, 8), ("ru", wiki("20231101.ru"), 32, 8),
                             ("code", code(), 48, 8)]:
        c = chunks(it, nc + nt)
        calib += c[:nc]
        test[name] = torch.tensor(c[nc:])
        print("data", name, len(c), flush=True)
    random.Random(1).shuffle(calib)
    d = {"calib": torch.tensor(calib), "test": test}
    torch.save(d, path)
    return d


@torch.no_grad()
def hidden(lm, ids):
    return lm(input_ids=ids.to(DEV), use_cache=False).last_hidden_state


def logprobs(head, h):
    z = head(h).float()
    mult, cap = 0.19611613513818404, 20.0  # output_multiplier, final_logit_softcapping
    z = cap * torch.tanh(z * mult / cap)
    return F.log_softmax(z, -1)


@torch.no_grad()
def reference(lm, head, test):
    """Dense model outputs on the test chunks (kept on CPU)."""
    ref = {}
    for name, ids in test.items():
        ref[name] = []
        for row in ids:
            lp = logprobs(head, hidden(lm, row[None]))[0]
            ref[name].append(lp.cpu())
    return ref


@torch.no_grad()
def evaluate(lm, head, test, ref, nchunks=None):
    """Top-1 agreement and KL(dense || candidate), plus cross-entropy on the real next token."""
    res = {}
    for name, ids in test.items():
        agree = kl = ce = ce_ref = n = 0
        for i, row in enumerate(ids[:nchunks]):
            lp = logprobs(head, hidden(lm, row[None]))[0]
            r = ref[name][i].to(DEV).float()
            r = r - r.logsumexp(-1, keepdim=True)
            tgt = row[1:].to(DEV)
            agree += (lp.argmax(-1) == r.argmax(-1)).sum().item()
            kl += (r.exp() * (r - lp)).sum().item()
            ce += F.nll_loss(lp[:-1], tgt, reduction="sum").item()
            ce_ref += F.nll_loss(r[:-1], tgt, reduction="sum").item()
            n += lp.shape[0]
        m = len(ids[:nchunks]) * (ids.shape[1] - 1)
        res[name] = {"top1": agree / n, "kl": kl / n, "ce": ce / m, "ce_dense": ce_ref / m}
    avg = {k: sum(v[k] for v in res.values()) / len(res) for k in ["top1", "kl", "ce", "ce_dense"]}
    res["avg"] = avg
    return res
