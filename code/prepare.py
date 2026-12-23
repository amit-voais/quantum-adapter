"""Run the frozen first layers once, cache them, prove the cached path equals the full model, time a step."""
import time, torch, torch.nn.functional as F
from common import *
from adapters import *
m, tok = load(); T = Tail(m); (ROOT / "cache").mkdir(exist_ok=True)
for split, n in (("train", 3200), ("validation", 200), ("test", 500)):
    ids = blocks(tok, split, n); t = time.time()
    h = torch.cat([T.head_states(b).half().cpu() for b in ids.split(32)])
    assert torch.isfinite(h).all(); torch.save({"ids": ids, "h": h}, ROOT / f"cache/{split}.pt")
    print(split, tuple(h.shape), f"{time.time()-t:.0f}s", flush=True)
b, hb = ids[:16], h[:16].to(DEV).float()
with torch.no_grad():
    full = m(b.to(DEV)).logits[:, :-1]; full = F.cross_entropy(full.reshape(-1, full.shape[-1]), b[:, 1:].reshape(-1).to(DEV)).item()
    ours = T.loss(hb, b).item(); print(f"full model loss {full:.5f}  cached path {ours:.5f}"); assert abs(full - ours) < 2e-3
    for name, ad in (("lora", LoRA(T.sites, 4)), ("gen", GenLoRA(T.sites, 4)), ("cay_hw", Cayley2Q(T.sites)), ("cay", Cayley2Q(T.sites, False))):
        ad.to(DEV).prepare(); T.attach(ad); z = T.loss(hb, b).item(); T.attach(None)
        print(f"{name}: {sum(p.numel() for p in ad.parameters())} params, untrained loss {z:.5f}"); assert abs(z - ours) < 1e-3
for name, ad in (("lora", LoRA(T.sites, 4)), ("gen", GenLoRA(T.sites, 4)), ("cay_hw", Cayley2Q(T.sites))):
    ad.to(DEV); T.attach(ad); o = torch.optim.Adam(ad.parameters(), 1e-3); t = time.time()
    for i in range(8):
        if i == 2: torch.mps.synchronize(); t = time.time()
        ad.prepare(); l = T.loss(hb, b); o.zero_grad(); l.backward(); o.step()
    torch.mps.synchronize(); print(f"{name}: {(time.time()-t)/6:.2f}s/step, loss {l.item():.4f}")
print("ALL OK")
