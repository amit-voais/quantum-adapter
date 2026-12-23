"""Small differentiable quantum simulator (RY + CNOT ring). Amplitudes stay real."""
import math, torch

def circuit_probs(theta):
    """theta: (layers, n). Returns the 2^n measurement probabilities. Qubit 0 = most significant bit."""
    L, n = theta.shape
    psi = torch.zeros(2 ** n, device=theta.device, dtype=theta.dtype); psi[0] = 1.0
    psi = psi.view([2] * n)
    for l in range(L):
        for q in range(n):
            c, s = torch.cos(theta[l, q] / 2), torch.sin(theta[l, q] / 2)
            a, b = psi.select(q, 0), psi.select(q, 1)
            psi = torch.stack([c * a - s * b, s * a + c * b], dim=q)
        for q in range(n):                       # CNOT q -> q+1, closed ring
            t = (q + 1) % n
            a, b = psi.select(q, 0), psi.select(q, 1)
            td = t if t < q else t - 1           # axis of t once q is removed
            psi = torch.stack([a, b.flip(td)], dim=q)
    return psi.reshape(-1) ** 2

def measure(p, shots=None, depol=0.0, gen=None):
    """What a real device returns: depolarised probabilities, estimated from a finite number of shots."""
    d = p.shape[-1]
    q = ((1 - depol) * p + depol / d).cpu().double().clamp_min(0)
    q = q / q.sum(-1, keepdim=True)
    if shots:
        flat = q.reshape(-1, d)
        idx = torch.multinomial(flat, shots, replacement=True, generator=gen)
        q = torch.zeros_like(flat).scatter_add_(1, idx, torch.ones_like(idx, dtype=flat.dtype)).div_(shots).view(q.shape)
    return q.to(p.device, p.dtype)

def to_qasm(theta):
    L, n = theta.shape
    out = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for l in range(L):
        out += [f"ry({float(theta[l, q]):.8f}) q[{q}];" for q in range(n)]
        out += [f"cx q[{q}],q[{(q + 1) % n}];" for q in range(n)]
    return "\n".join(out + ["measure q -> c;"]) + "\n"
