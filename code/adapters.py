"""Adapters for a frozen LLM. Each hooks q_proj / v_proj of the last K layers."""
import math, torch, torch.nn as nn
from qsim import circuit_probs, measure

class LoRA(nn.Module):
    """Plain LoRA. sites: list of (key, d_in, d_out)."""
    def __init__(s, sites, r):
        super().__init__(); s.r = r
        s.A = nn.ParameterDict({k: nn.Parameter(torch.randn(r, i) / math.sqrt(i)) for k, i, o in sites})
        s.B = nn.ParameterDict({k: nn.Parameter(torch.zeros(o, r)) for k, i, o in sites})
    def prepare(s): pass
    def apply(s, k, lin, x):
        y = lin(x)
        return y + (x @ s.A[k].T) @ s.B[k].T if k in s.A else y

class GenLoRA(nn.Module):
    """LoRA whose weights are written by a generator (idea of QPA, arXiv 2410.09846):
    circuit -> probability of each bitstring -> small MLP(bits, prob) -> one chunk of LoRA weights.
    mode: 'trained' circuit | 'frozen' random circuit | 'none' (prob replaced by a constant)
    | 'classical' (the same number of trained angles in ordinary cosines, no quantum state)."""
    def __init__(s, sites, r, chunk=64, hidden=32, layers=8, mode="trained"):
        super().__init__(); s.sites, s.r, s.mode, s.shots, s.depol, s.gen = sites, r, mode, None, 0.0, None
        s.m = sum(r * (i + o) for _, i, o in sites); s.nc = math.ceil(s.m / chunk); s.n = math.ceil(math.log2(s.nc))
        th = torch.rand(layers, s.n) * 2 * math.pi
        if mode in ("trained", "classical"): s.theta = nn.Parameter(th)
        else: s.register_buffer("theta", th)
        if mode == "classical": s.register_buffer("phase", torch.rand(layers) * 2 * math.pi)   # fixed; breaks the k / not-k symmetry
        s.mlp = nn.Sequential(nn.Linear(s.n + 1, hidden), nn.Tanh(), nn.Linear(hidden, chunk))
        nn.init.zeros_(s.mlp[2].weight); nn.init.zeros_(s.mlp[2].bias)      # start = base model
        k = torch.arange(s.nc)
        s.register_buffer("bits", torch.stack([(k >> (s.n - 1 - q)) & 1 for q in range(s.n)], 1).float() * 2 - 1)
        for key, i, o in sites: s.register_buffer("A0_" + key, torch.randn(r, i) / math.sqrt(i))  # fixed, untrained
        s.W = {}
    def prepare(s):
        if s.mode == "none": f = torch.ones(s.nc, 1, device=s.bits.device)
        elif s.mode == "classical":                       # same 80 trained numbers in plain cosines, spread matched to the circuit's (~1.5)
            f = 1 + 1.5 * math.sqrt(2 / len(s.theta)) * torch.cos(s.bits @ s.theta.T + s.phase).sum(1, keepdim=True)
        else:
            p = circuit_probs(s.theta)
            if s.shots or s.depol: p = measure(p, s.shots, s.depol, s.gen)
            f = (p[: s.nc] * 2 ** s.n)[:, None]
        v = s.mlp(torch.cat([s.bits, f], 1)).reshape(-1); j = 0
        for k, i, o in s.sites:
            a = v[j:j + s.r * i].view(s.r, i); j += s.r * i
            b = v[j:j + s.r * o].view(o, s.r); j += s.r * o
            s.W[k] = (getattr(s, "A0_" + k) + a / math.sqrt(i), b)
    def apply(s, k, lin, x):
        y = lin(x)
        if k not in s.W: return y
        a, b = s.W[k]; return y + (x @ a.T) @ b.T

class Cayley2Q(nn.Module):
    """2-qubit block rotations on the layer input (idea of arXiv 2605.05914).
    hardware=True : y = W(|Qx| * sign x), the form a QPU can return from counts.
    hardware=False: y = W(Qx), same parameters, purely classical rotation."""
    def __init__(s, sites, hardware=True):
        super().__init__(); s.hw, s.shots, s.depol, s.gen, s.Q = hardware, None, 0.0, None, {}
        s.S = nn.ParameterDict({k: nn.Parameter(torch.zeros(i // 4, 6)) for k, i, o in sites})
        s.register_buffer("iu", torch.triu_indices(4, 4, 1))
    def prepare(s):
        for k, v in s.S.items():
            M = torch.zeros(v.shape[0], 16, device=v.device).index_add(1, s.iu[0] * 4 + s.iu[1], v).view(-1, 4, 4)
            K = M - M.transpose(1, 2); I = torch.eye(4, device=v.device).expand_as(K)
            s.Q[k] = _inv4(I + K) @ (I - K)
    def apply(s, k, lin, x):
        if k not in s.Q: return lin(x)
        z = x.reshape(*x.shape[:-1], -1, 4); q = torch.einsum("bij,...bj->...bi", s.Q[k], z)
        if s.hw:
            if s.shots or s.depol:
                nrm = z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                q = measure((q / nrm) ** 2, s.shots, s.depol, s.gen).sqrt() * nrm
            q = q.abs() * torch.where(z < 0, -1.0, 1.0)
        return lin(q.reshape(x.shape))

def _inv4(M):
    """Inverse of I+K (K skew) by Newton-free block formula, so it runs on the Mac GPU."""
    A, B, C, D = M[:, :2, :2], M[:, :2, 2:], M[:, 2:, :2], M[:, 2:, 2:]
    def inv2(m):
        det = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
        return torch.stack([torch.stack([m[:, 1, 1], -m[:, 0, 1]], 1), torch.stack([-m[:, 1, 0], m[:, 0, 0]], 1)], 1) / det[:, None, None]
    Ai = inv2(A); S = inv2(D - C @ Ai @ B)
    return torch.cat([torch.cat([Ai + Ai @ B @ S @ C @ Ai, -Ai @ B @ S], 2), torch.cat([-S @ C @ Ai, S], 2)], 1)
