#!/usr/bin/env python3
"""What tools/oracle/qsa_int4.py makes of made-up rows, for tests/kernels/qsa_int4_sim_test.cc to hold bit for bit to the
host twin of the kernels that choose a sparse attention's blocks.

    qsa_int4_fixture.py [--out tests/kernels/qsa_int4_fixture.safetensors]

The rows are no part of the file: the test makes the same ones (value()). For each width D (128 with 4 query heads, 256 with
16): the packed queries of the last ROWS of POSITIONS rows, every block's packed key, and of each of those rows the scores and
the chosen blocks. The rows are of many magnitudes, with outlier channels, a block of zeros, and blocks that repeat, so that
scores tie.
"""
import argparse
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import torch  # noqa: E402

spec = importlib.util.spec_from_file_location("qsa_int4", os.path.join(_HERE, "qsa_int4.py"))
I4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(I4)

POSITIONS, ROWS, RATIO, TOP, ROT = 2400, 6, 4, 512, 64


def value(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    """Numbers of 1 / 1,024 in [-1, 1), by a hash of the place: exact in fp32, the same in the test."""
    n = 1
    for d in shape:
        n *= d
    x = (torch.arange(n, dtype=torch.int64) + seed * 0x1000000) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return ((x & 2047).float() - 1024.0).reshape(shape) / 1024.0


def case(heads: int, D: int) -> dict[str, torch.Tensor]:
    idx = value(1, (POSITIONS, heads + 1, D))
    idx *= torch.pow(2.0, (torch.arange(POSITIONS) % 13 - 8).float())[:, None, None]   # 1 / 256 .. 16 by the row
    idx[:, :, 5] *= 32.0
    idx[8:12] = 0.0
    wq, wk = value(2, (D,)) / 2, value(3, (D,)) / 2
    cos, sin = value(4, (POSITIONS, ROT // 2)), value(5, (POSITIONS, ROT // 2))
    for t in (idx, cos, sin):
        t[1200:1600] = t[800:1200].clone()
    cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
    q = I4.queries(idx[-ROWS:, :heads], wq, cos[-ROWS:], sin[-ROWS:])
    keys = I4.block_keys(idx[:, heads], RATIO, wk, cos[::RATIO], sin[::RATIO])
    scores, chosen = torch.zeros(ROWS, POSITIONS // RATIO), torch.zeros((ROWS, TOP), dtype=torch.int32)
    for r in range(ROWS):
        n = (POSITIONS - ROWS + r + 1) // RATIO
        scores[r, :n] = I4.scores(q[r], keys[:n])
        chosen[r] = I4.top(scores[r, :n], TOP).sort().values
    return {"q_codes": q[..., :D].to(torch.int8), "q_scales": q[..., D:], "key_codes": keys[:, :D].to(torch.int8),
            "key_scales": keys[:, D:], "scores": scores, "chosen": chosen}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(_HERE, "..", "..", "tests", "kernels", "qsa_int4_fixture.safetensors"))
    a = ap.parse_args()
    from safetensors.torch import save_file
    t = {f"{D}.{k}": v.contiguous() for heads, D in ((4, 128), (16, 256)) for k, v in case(heads, D).items()}
    save_file(t, a.out)
    print(f"{a.out}: {os.path.getsize(a.out)} bytes")


if __name__ == "__main__":
    main()
