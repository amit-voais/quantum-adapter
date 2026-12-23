"""Frozen SmolLM2-135M, cut in two: the first layers run once and are cached, adapters live in the last K."""
import os, math, torch, torch.nn.functional as F
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
K, SEQ = 6, 256
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = ROOT / "models/SmolLM2-135M"
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="sdpa").to(DEV).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, AutoTokenizer.from_pretrained(d)
def blocks(tok, split, n=None):
    import pyarrow.parquet as pq
    t = "".join(pq.read_table(ROOT / f"data/{split}.parquet")["text"].to_pylist())
    if n: t = t[: n * SEQ * 7]
    ids = torch.tensor(tok(t, verbose=False)["input_ids"]); c = len(ids) // SEQ
    return ids[: c * SEQ].view(c, SEQ)[:n]
class Tail:
    """Last K layers + head, with an adapter patched in."""
    def __init__(s, m):
        s.m, s.layers = m.model, m.model.layers[-K:]; s.emb = m.model.embed_tokens.weight
        pos = torch.arange(SEQ, device=DEV)[None]; s.pos = pos
        s.pe = m.model.rotary_emb(torch.zeros(1, SEQ, 1, device=DEV), pos)
        s.sites = [(f"{l}_{n}", getattr(L.self_attn, n).in_features, getattr(L.self_attn, n).out_features) for l, L in enumerate(s.layers) for n in ("q_proj", "v_proj")]
        s.lin = {k: getattr(s.layers[int(k[0])].self_attn, k[2:]) for k, _, _ in s.sites}; s.orig = {k: v.forward for k, v in s.lin.items()}
    def attach(s, ad):
        for k, l in s.lin.items():
            l.forward = s.orig[k] if ad is None else (lambda x, k=k: ad.apply(k, s.orig[k], x))
    @torch.no_grad()
    def head_states(s, ids):
        h = s.m.embed_tokens(ids.to(DEV))
        for L in s.m.layers[:-K]: h = _out(L(h, position_embeddings=s.pe, position_ids=s.pos, attention_mask=None))
        return h
    def loss(s, h, ids, reduction="mean"):
        for L in s.layers: h = _out(L(h, position_embeddings=s.pe, position_ids=s.pos, attention_mask=None))
        lg = s.m.norm(h)[:, :-1] @ s.emb.T
        l = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1).to(DEV), reduction="none").view(len(ids), -1).mean(1)
        return l.mean() if reduction == "mean" else l
def _out(o): return o[0] if isinstance(o, tuple) else o
