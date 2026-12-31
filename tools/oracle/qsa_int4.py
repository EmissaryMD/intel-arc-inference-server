"""The choice of positions as the engine makes it, for the fp32 reference (qwen4exp_ref.py forced --selection int4): the
sparse attention's block scores in int4 x int4 after a Hadamard, by the rule of src/kernels/sparse_attention/select.cl
(QSA_I4H). tests/kernels/qsa_int4_sim_test.cc holds every function here bit for bit to the kernel test's host twin
(tests/kernels/qwen4exp_ref.h qsa_*), on the rows of qsa_int4_fixture.py.

Vectors are fp32 tensors [..., D], D 128 or 256. A packed vector is [..., D + D / 64]: the int4 codes as whole numbers, then
the scale of each group of 64.
"""
import torch

GROUP = 64
EPS = 1e-6


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def norm_rope(x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (bf16 values) through the RMS norm (1 + weight) and the rotation of its first dims, each step rounded to bf16.
    cos, sin: [..., R] of the row's position, for the R rotated dims."""
    D = x.shape[-1]
    red = x * x
    while red.shape[-1] > 1:   # the kernel's tree: the two halves, down to one
        h = red.shape[-1] // 2
        red = red[..., :h] + red[..., h:]
    n = bf16(x * (1.0 / torch.sqrt(red / D + EPS)) * (1.0 + weight.float()))
    R = cos.shape[-1]
    a, b = n[..., : R // 2], n[..., R // 2: R]
    turned = bf16(bf16(n[..., :R] * bf16(cos.float())) + bf16(torch.cat([-b, a], -1) * bf16(sin.float())))
    return torch.cat([turned, n[..., R:]], -1)


def pack(x: torch.Tensor) -> torch.Tensor:
    """The unscaled Hadamard, then int4 [-7, 7] by the largest value of each group of 64."""
    D, h = x.shape[-1], 1
    while h < D:
        y = x.unflatten(-1, (D // (2 * h), 2, h))
        x = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], -2).flatten(-3)
        h *= 2
    y = x.unflatten(-1, (D // GROUP, GROUP))
    scale = y.abs().amax(-1) / 7.0
    code = torch.where(scale[..., None] == 0, 0.0, torch.round(y / scale[..., None]).clamp(-7, 7))
    return torch.cat([code.flatten(-2), scale], -1)


def queries(q: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The indexer's query heads q [rows, heads, D] as the product leaves them; cos, sin [rows, R]."""
    return pack(norm_rope(bf16(q), weight, cos[:, None], sin[:, None]))


def block_keys(raw: torch.Tensor, ratio: int, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The keys of whole blocks: raw [blocks x ratio, D]; cos, sin [blocks, R] of each block's first position."""
    k = bf16(raw).unflatten(0, (-1, ratio))
    total = k[:, 0]
    for i in range(1, ratio):
        total = total + k[:, i]
    return pack(norm_rope(bf16(total / ratio), weight, cos, sin))


def scores(q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """A row's scores [blocks]: q [heads, D + G] and keys [blocks, D + G], packed."""
    G = q.shape[-1] // (GROUP + 1)
    D = G * GROUP
    s = None
    for h in range(q.shape[0]):
        a = None
        for g in range(G):
            dot = keys[:, g * GROUP:(g + 1) * GROUP] @ q[h, g * GROUP:(g + 1) * GROUP]   # whole numbers: exact
            term = dot * (q[h, D + g] * keys[:, D + g])
            a = term if a is None else a + term
        r = torch.relu(a * (1.0 / D))
        s = r if s is None else s + r
    return s / torch.sqrt(torch.tensor(float(D), dtype=torch.float64)).float().to(s.device)


def top(s: torch.Tensor, n: int) -> torch.Tensor:
    """The n best blocks, of equal ones the lower."""
    return torch.sort(s, descending=True, stable=True).indices[:n]
