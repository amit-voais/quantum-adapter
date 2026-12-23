"""Fair race. Same data order, same steps, learning rate picked on validation, scored on test. Resumable."""
import json, time, sys, torch
from common import *
from adapters import *
STEPS, SWEEP, BS, LRS, SEEDS = 200, 60, 8, (3e-3, 1e-2, 3e-2), (0, 1, 2)
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True); LOG = OUT / "runs.jsonl"
def make(name, S):
    v = [s for s in S if s[0].endswith("v_proj")]
    return {"lora_r4": lambda: LoRA(S, 4), "lora_r1": lambda: LoRA(S, 1), "lora_tiny": lambda: LoRA(v[-3:], 1),
            "gen_quantum": lambda: GenLoRA(S, 4), "gen_frozen": lambda: GenLoRA(S, 4, mode="frozen"), "gen_nocircuit": lambda: GenLoRA(S, 4, mode="none"),
            "gen_classical_v2": lambda: GenLoRA(S, 4, mode="classical"),
            "cayley_qpu": lambda: Cayley2Q(S), "cayley_classical": lambda: Cayley2Q(S, False)}[name]().to(DEV)
NAMES = ["lora_r4", "lora_r1", "lora_tiny", "gen_quantum", "gen_frozen", "gen_nocircuit", "cayley_qpu", "cayley_classical", "gen_classical_v2"]
def data(s): d = torch.load(ROOT / f"cache/{s}.pt"); return d["ids"], d["h"]
@torch.no_grad()
def score(T, ad, ids, h, n=None):
    if ad: ad.prepare()
    T.attach(ad); r = torch.cat([T.loss(h[i:i + 20].to(DEV).float(), ids[i:i + 20], "none").cpu() for i in range(0, len(ids[:n]), 20)]); T.attach(None); return r
def train(T, name, lr, seed, steps, tr):
    torch.manual_seed(seed); ad = make(name, T.sites); g = torch.Generator().manual_seed(1000 + seed)
    order = torch.randperm(len(tr[0]), generator=g); o = torch.optim.Adam(ad.parameters(), lr); T.attach(ad)
    for i in range(steps):
        for q in o.param_groups: q["lr"] = lr * min(1, (i + 1) / 10) * (1 - i / steps)
        b = order[i * BS:(i + 1) * BS]; ad.prepare(); l = T.loss(tr[1][b].to(DEV).float(), tr[0][b]); o.zero_grad(); l.backward(); o.step()
    T.attach(None); return ad
if __name__ == "__main__":
    m, _ = load(); T = Tail(m); tr, va, te = data("train"), data("validation"), data("test")
    done = [json.loads(x) for x in LOG.read_text().splitlines()] if LOG.exists() else []
    def log(**k):
        done.append(k); LOG.open("a").write(json.dumps(k) + "\n"); print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in k.items() if a != "blocks"}, flush=True)
    if not any(d["kind"] == "base" for d in done):
        r = score(T, None, *te); log(kind="base", name="base", loss=r.mean().item(), blocks=r.tolist())
    for name in NAMES:
        sw = lambda: {d["lr"]: d["loss"] for d in done if d["kind"] == "sweep" and d["name"] == name}
        todo = list(LRS)
        while todo:
            lr = todo.pop(0)
            if lr not in sw():
                t = time.time(); ad = train(T, name, lr, 99, SWEEP, tr); log(kind="sweep", name=name, lr=lr, loss=score(T, ad, *va, 100).mean().item(), sec=time.time() - t)
            r = sw()
            if not todo and min(r, key=r.get) == max(r) and max(r) < 1: todo.append(round(max(r) * 3.2, 3))   # best is at the edge: go higher
    for seed in SEEDS:
        for name in NAMES:
            if any(d["kind"] == "test" and d["name"] == name and d["seed"] == seed for d in done): continue
            lr = min((d for d in done if d["kind"] == "sweep" and d["name"] == name), key=lambda d: d["loss"])["lr"]
            t = time.time(); ad = train(T, name, lr, seed, STEPS, tr); r = score(T, ad, *te)
            torch.save(ad.state_dict(), OUT / f"{name}_s{seed}.pt")
            log(kind="test", name=name, seed=seed, lr=lr, params=sum(p.numel() for p in ad.parameters()), loss=r.mean().item(), blocks=r.tolist(), sec=time.time() - t)
    print("DONE")
