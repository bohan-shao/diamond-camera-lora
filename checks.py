"""Offline invariant checks. Run before evaluation or after loading an adapter."""

import numpy as np
import torch

from evaluate import load_net, score, shift
from model import build, rollout
from scenes import SPLITS, dataset

torch.set_num_threads(4)
starts = [set(range(start, start + n)) for start, n in SPLITS.values()]
assert len(set.union(*starts)) == sum(map(len, starts))
v, a = dataset("val")
assert torch.equal(v[:, 3], v[:, -1])
assert torch.equal(v[:, 4:9], v[:, 10:15].flip(1))
assert torch.equal(a[:, 3:9], 7 - a[:, 9:])
v = v.float() / 255
m, _ = score(v[:, 4:], v, a)
assert (m[:, [0, 2, 3]] == 0).all()
assert np.allclose(m[:, [4, 6]], 1)
print("Direction estimator on ground truth:", m[:, 5].mean())
assert m[:, 5].mean() > 0.95
c, _ = score(v[:, 3:4].expand_as(v[:, 4:]), v, a)
assert (c[:, 3:6] == 0).all() and (c[:, 0] > 0).all()
s = shift(v[:, 3], a)
assert torch.equal(s[:, -1, :, :, 6:-6], v[:, 3, :, :, 6:-6])
base = build()
adapt = build(8)
x = v[:2, :4] * 2 - 1
cmd = a[:2, :4]
inp = (torch.randn_like(x[:, 0]), torch.tensor([0.2, 0.5]), x.flatten(1, 2), cmd)
with torch.no_grad():
    assert torch.equal(base(*inp), adapt(*inp))
    ck = torch.load("results/best.pt", map_location="cpu", weights_only=True)
    for name, t in adapt.named_parameters():
        if t.requires_grad:
            t.copy_(ck["adapter"][name])
    merged = load_net("results/best.pt")
    assert torch.allclose(adapt(*inp), merged(*inp), atol=1e-5)
    assert not torch.allclose(base(*inp), merged(*inp))
    z = torch.randn(2, 2, 3, 64, 64)
    y = rollout(merged, x, a[:2], z)
    assert torch.isfinite(y).all()
    assert torch.equal(y, rollout(merged, x, a[:2], z))
    assert torch.equal(y[:, :1], rollout(merged, x, a[:2, :4], z[:, :1]))
print(
    "PASS: disjoint seeds, exact return, motion metric, copy and shift controls, zero LoRA, saved adapter, deterministic rollout."
)
