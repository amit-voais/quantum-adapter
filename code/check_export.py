"""The exported file must behave as a normal LoRA in the standard PEFT library, with the full model."""
import math, torch, torch.nn.functional as F
from common import *
from adapters import *
from run import make, data, score, OUT
from peft import PeftModel
m, _ = load(); T = Tail(m); ids, h = data("test")
ad = make("gen_quantum", T.sites); ad.load_state_dict(torch.load(OUT / "gen_quantum_s0.pt"))
base, ours = score(T, None, ids, h, 40).mean().item(), score(T, ad, ids, h, 40).mean().item()
T.attach(None)
for l in T.lin.values(): l.__dict__.pop("forward", None)
p = PeftModel.from_pretrained(m, ROOT / "export").eval(); L = []
with torch.no_grad():
    for b in ids[:40].split(8):
        g = p(b.to(DEV)).logits[:, :-1]; L.append(F.cross_entropy(g.reshape(-1, g.shape[-1]), b[:, 1:].reshape(-1).to(DEV)).item())
x = sum(L) / len(L); print(f"base {base:.4f} | our quantum adapter {ours:.4f} | same file in PEFT {x:.4f}"); assert abs(x - ours) < 3e-3 and base - x > .05; print("EXPORT OK")
