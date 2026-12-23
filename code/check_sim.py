"""Our simulator must agree with PennyLane, and the block rotations must really be rotations."""
import torch, pennylane as qml
from qsim import circuit_probs, measure
from adapters import _inv4, Cayley2Q
torch.manual_seed(0)
for n in (2, 3, 6, 10):
    th = torch.rand(3, n, dtype=torch.float64) * 6.28
    dev = qml.device("default.qubit", wires=n)
    @qml.qnode(dev)
    def c(t):
        for l in range(3):
            for q in range(n): qml.RY(t[l, q], wires=q)
            for q in range(n): qml.CNOT(wires=[q, (q + 1) % n])
        return qml.probs(wires=range(n))
    e = (torch.as_tensor(c(th.numpy())) - circuit_probs(th)).abs().max().item()
    print(f"{n} qubits: max diff vs PennyLane {e:.1e}"); assert e < 1e-10
ad = Cayley2Q([("a", 16, 4)]); ad.S["a"].data.normal_(); ad.prepare(); Q = ad.Q["a"]
e = (Q @ Q.transpose(1, 2) - torch.eye(4)).abs().max().item(); print(f"Cayley blocks orthogonal: {e:.1e}"); assert e < 1e-5
p = circuit_probs(torch.rand(2, 4)); m = measure(p, 200000); print(f"shot sampling error at 200k shots: {(p-m).abs().max():.4f}"); assert (p - m).abs().max() < .01
print("ALL OK")
