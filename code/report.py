"""Tables from results/runs.jsonl (no model needed)."""
import json, math, statistics as st, collections
from pathlib import Path
D = [json.loads(x) for x in (Path(__file__).resolve().parent.parent / "results/runs.jsonl").read_text().splitlines()]
base = next(d for d in D if d["kind"] == "base"); R = collections.defaultdict(dict)
for d in D:
    if d["kind"] == "test": R[d["name"]][d["seed"]] = d
print(f"base ppl {math.exp(base['loss']):.2f}")
for n, r in sorted(R.items(), key=lambda t: st.mean(x["loss"] for x in t[1].values())):
    p = [math.exp(x["loss"]) for x in r.values()]
    print(f"| {n} | {r[0]['params']:,} | {r[0]['lr']} | {st.mean(p):.2f} | {min(p):.2f} to {max(p):.2f} | {len(p)} |")
print("\npaired loss difference per seed (negative = first is better), 95% interval over text blocks")
for a, b in (("gen_quantum", "gen_classical_v2"), ("gen_quantum", "gen_frozen"), ("gen_quantum", "gen_nocircuit"), ("gen_quantum", "lora_tiny"), ("cayley_qpu", "cayley_classical")):
    for s in sorted(set(R[a]) & set(R[b])):
        x = [u - v for u, v in zip(R[a][s]["blocks"], R[b][s]["blocks"])]; print(f"{a} vs {b}, seed {s}: {st.mean(x):+.4f} +/- {1.96 * st.stdev(x) / len(x) ** .5:.4f}")
