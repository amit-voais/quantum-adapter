# Quantum Adapter

A small, checkable experiment: can a quantum circuit write the fine-tuning weights (LoRA) of a language model, and does the quantum part earn its place?

**Short answer: it works, but an ordinary LoRA of similar size is better.** Everything here ran in simulation on one Mac. No quantum computer was used, and we claim no quantum advantage.

> **License: research use only.** The source is available for study, teaching and research. Any product, service or business use needs written permission. Because of that limit this is *source-available*, not "open source" in the OSI sense. See [LICENSE](LICENSE).

## How it works

1. A 10-qubit circuit (8 layers of RY rotations and a ring of CNOTs, 80 trained angles) gives 1,024 outcome probabilities.
2. A small classical network reads each outcome's bits and its probability and writes 64 weights.
3. Together that makes the 46,080 weights of a rank-4 LoRA for the last 6 layers of [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).
4. After training, the circuit is no longer needed. `export/` holds a normal LoRA file that loads in PEFT. `export/circuit.qasm` is the trained circuit.

The idea follows Quantum Parameter Adaptation ([arXiv 2410.09846](https://arxiv.org/abs/2410.09846)). The `cayley` adapters follow [arXiv 2605.05914](https://arxiv.org/abs/2605.05914). This is an independent implementation, not the authors' code.

## Results

WikiText-2 test perplexity, lower is better. 500 blocks of 256 tokens, 200 training steps, 3 seeds. The learning rate of each adapter was picked on validation text.

| Adapter | Trained parameters | Perplexity (mean) | Range over seeds |
|---|---|---|---|
| none (base model) | 0 | 25.55 | |
| LoRA, rank 4 | 46,080 | **18.76** | 18.75 to 18.78 |
| LoRA, rank 1 | 11,520 | 19.46 | 19.44 to 19.47 |
| 2-qubit block rotation, ordinary form | 10,368 | 21.35 | 21.35 to 21.35 |
| **LoRA, rank 1, three layers only** | 2,304 | **21.43** | 21.42 to 21.44 |
| generator, 80 numbers in ordinary cosines | 2,576 | 22.00 | 21.82 to 22.09 |
| **generator, trained quantum circuit** | 2,576 | **22.05** | 21.94 to 22.19 |
| generator, random frozen circuit | 2,496 | 22.17 | 22.07 to 22.29 |
| generator, no circuit | 2,496 | 22.27 | 22.17 to 22.46 |
| 2-qubit block rotation, form a quantum device can return | 10,368 | 22.53 | 22.52 to 22.53 |

What we take from it:

- **A plain LoRA with fewer parameters beats the quantum generator** in this setting, on all 3 seeds.
- **Most of the gain comes from the classical generator.** Taking the circuit out keeps about 94% of it.
- **Training the circuit helps a little** compared with a frozen one: about 0.5% lower perplexity, on all 3 seeds.
- **That small gain is not specific to quantum.** The same 80 trained numbers in ordinary cosines do as well (better on one seed, slightly worse on two).

`results/runs.jsonl` also has rows named `gen_classical`. That was a first, badly scaled version of the cosine control (22.19). A review caught it and `gen_classical_v2` replaced it.

### With simulated device noise

First 100 test blocks, mean of 3 seeds, 5 noise draws each. Do not compare these with the table above, which uses more text.

| Row | Perplexity |
|---|---|
| base model | 24.61 |
| generator, no circuit | 21.31 |
| generator, frozen circuit, no noise | 21.16 |
| trained circuit, no noise | 20.99 |
| trained circuit, 8,192 shots | 21.03 |
| trained circuit, 1M shots, gate noise only | 21.06 |
| trained circuit, 8,192 shots, gate noise only | 21.11 |
| trained circuit, 1M shots, 45% noise | 21.16 |
| trained circuit, 8,192 shots, 45% noise | 21.23 |
| trained circuit, 8,192 shots, 60% noise | 21.39 |
| 2-qubit rotation, no noise | 21.39 |
| 2-qubit rotation, 8,192 shots, 1.2% noise | 21.52 |

The adapter as a whole survives noise. The circuit's own small gain over a frozen circuit shrinks and is gone at about 45% noise.

"Gate noise only" assumes 0.4% error per CNOT and that every pair of qubits is connected. It leaves out routing, idle time and readout errors, so a real device may be worse. The 45% and 60% rows are guesses for that, not measurements.

## Limits

- One 135M model, about 2,500 trained parameters, 200 steps, 3 seeds. This does not test the larger settings of the QPA paper and does not refute it.
- The learning-rate search is coarse next to the small differences between the generator variants.
- The generator also uses 27,648 fixed random numbers (untrained). They are not in the parameter count.
- The classical control matches the circuit in parameter count and in spread at the start of training, not in the full shape of its values.
- 10 qubits are easy to simulate, so a real quantum computer would add noise and no benefit at this size.
- The two rotation adapters use the same parameterisation but were trained separately. The placement also differs from the paper's.

## Run it

```bash
pip install -r requirements.txt
sh code/download.sh          # base model and text, about 280 MB
cd code
python check_sim.py          # simulator against PennyLane
python prepare.py            # caches the frozen layers
python run.py                # training runs; delete results/ first to start fresh
python hardware.py           # noise test and export
python check_export.py       # loads the export in PEFT
python report.py             # tables from results/runs.jsonl
```

Tested on an Apple M4 with 24 GB of memory.

## Third-party material

SmolLM2-135M (Apache-2.0) and WikiText-2 (CC BY-SA) are downloaded, not included. They keep their own licenses.

## Cite

Yadav, A. (2026). *Quantum Adapter*. https://github.com/amit-voais/quantum-adapter
