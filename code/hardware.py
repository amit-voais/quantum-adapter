"""What survives on a real device? Finite shots + gate noise, and the export that makes the adapter usable today."""
import json, math, torch
from common import *
from adapters import *
import adapters
from qsim import circuit_probs, to_qasm
from run import make, data, score, OUT
CZ = 0.004   # error per two-qubit gate incl. its 1-qubit gates: arXiv 2605.05914 gives 1.2% for a 3-CZ circuit
def poisson_measure(p, shots=None, depol=0.0, gen=None):
    """Fast multinomial for millions of tiny circuits (Poisson counts, then normalised)."""
    q = ((1 - depol) * p + depol / p.shape[-1]).clamp_min(0)
    if shots: q = torch.poisson(q.cpu() * shots, generator=gen).to(p.device).clamp_min(0); q = q / q.sum(-1, keepdim=True).clamp_min(1)
    return q
m, _ = load(); T = Tail(m); te = data("test"); res = {}
def ppl(r): return math.exp(r.mean().item())
NB, REP = 100, 5     # same first 100 test blocks for every row; every noisy row averages 5 independent noise draws
def row(tag, f, reps=1): res.setdefault(tag, []).append(sum(f(k) for k in range(reps)) / reps)
with torch.no_grad():
    row("base model", lambda k: ppl(score(T, None, *te, NB)))
    for seed in (0, 1, 2):
        def got(n): a = make(n, T.sites); a.load_state_dict(torch.load(OUT / f"{n}_s{seed}.pt")); return a
        ad = got("gen_quantum"); ncz = ad.theta.numel(); dep = 1 - (1 - CZ) ** ncz
        for n in ("gen_frozen", "gen_nocircuit"): c = got(n); row(f"{n} | ideal", lambda k: ppl(score(T, c, *te, NB)))
        def noisy(a, sh, d):
            def f(k): a.shots, a.depol, a.gen = sh, d, torch.Generator().manual_seed(100 * seed + k); return ppl(score(T, a, *te, NB))
            return f
        # dep: gate errors only, every qubit pair connected. 0.45 / 0.6: guesses that leave room for routing, idling and readout.
        for tag, sh, d in (("ideal", None, 0), ("8192 shots", 8192, 0), ("8192 shots, gate noise only", 8192, dep), ("1M shots, gate noise only", 10 ** 6, dep), ("8192 shots, 45% noise", 8192, .45), ("1M shots, 45% noise", 10 ** 6, .45), ("8192 shots, 60% noise", 8192, .6)):
            row(f"gen_quantum | {tag}", noisy(ad, sh, d), REP if sh else 1)
        cy = got("cayley_qpu"); adapters.measure = poisson_measure
        for tag, sh, d in (("ideal", None, 0), ("8192 shots, 1.2% noise", 8192, .012)): row(f"cayley_qpu | {tag}", noisy(cy, sh, d))
        adapters.measure = measure; print("seed", seed, "done", flush=True)
    for k, v in res.items(): print(f"{k:45s} {sum(v)/len(v):.3f}  {[round(x, 3) for x in v]}")
    # export: one circuit run -> an ordinary LoRA file, no quantum computer at inference
    ad = make("gen_quantum", T.sites); ad.load_state_dict(torch.load(OUT / "gen_quantum_s0.pt")); ad.prepare(); (ROOT / "export").mkdir(exist_ok=True)
    first = len(T.m.layers) - K; sd = {}
    for k, (a, b) in ad.W.items():
        base = f"base_model.model.model.layers.{first + int(k[0])}.self_attn.{k[2:]}"; sd[base + ".lora_A.weight"] = a.cpu().contiguous(); sd[base + ".lora_B.weight"] = b.cpu().contiguous()
    from safetensors.torch import save_file
    save_file(sd, ROOT / "export/adapter_model.safetensors")
    json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 4, "lora_alpha": 4, "lora_dropout": 0.0, "bias": "none", "target_modules": ["q_proj", "v_proj"], "layers_to_transform": list(range(first, first + K)), "base_model_name_or_path": "HuggingFaceTB/SmolLM2-135M"}, open(ROOT / "export/adapter_config.json", "w"), indent=1)
    (ROOT / "export/circuit.qasm").write_text(to_qasm(ad.theta.cpu()))
res["gates"] = {"test_blocks": NB, "noise_draws": REP, "gen_quantum_cz": ncz, "gen_quantum_qubits": ad.n, "gen_quantum_depol": dep, "cayley_circuits_per_token": sum(i // 4 for _, i, _ in T.sites)}
json.dump(res, open(OUT / "hardware.json", "w"), indent=1); print(res["gates"], "\nDONE")
