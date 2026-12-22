"""Paired rollout evaluation, using the same initial noise for every learned model."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from model import adapter, build, merge, rollout
from scenes import SPLITS, dataset

ROOT = Path("results")
SEEDS = (713, 2027, 4401)
NAMES = ("copy", "shift", "base", "lora", "reversed")
METRICS = ("mae", "psnr", "delta_mae", "last_mae", "motion_ratio", "direction", "sharpness_ratio")


def load_net(path=None):
    if path is None:
        return build().eval()
    ck = torch.load(path, weights_only=True, map_location="cpu")
    net = build(ck["rank"])
    assert adapter(net).keys() == ck["adapter"].keys()
    with torch.no_grad():
        for name, t in net.named_parameters():
            if t.requires_grad:
                t.copy_(ck["adapter"][name])
    return merge(net)


def shift(last, a):
    # A single-plane camera pan at one pixel per step. Replicate boundary pixels.
    out = []
    for cmd in a[:, 3:].T:
        left = torch.cat([last[:, :, :, 1:], last[:, :, :, -1:]], -1)
        right = torch.cat([last[:, :, :, :1], last[:, :, :, :-1]], -1)
        last = torch.where((cmd == 3)[:, None, None, None], left, right)
        out.append(last)
    return torch.stack(out, dim=1)


def score(y, v, commands):
    # y,v: [B,T,C,H,W], both in [0,1]; v includes context.
    gt = v[:, 4:]
    prev = torch.cat([v[:, 3:4], y[:, :-1]], 1)
    dims = (2, 3, 4)
    err = (y - gt).abs().mean(dims)
    dy = y - prev
    dg = gt - v[:, 3:-1]
    # Estimate the shift on a band of mid-distance buildings by block matching.
    # Count ties / still images as zero displacement, hence incorrect.
    band = y[:, :, :, 31:48, 2:-2]
    costs = torch.stack(
        [(band - prev[:, :, :, 31:48, 2 + d : 62 + d]).abs().mean(dims) for d in (0, -1, 1, -2, 2)],
        -1,
    )
    winner = torch.tensor([0, -1, 1, -2, 2])[costs.argmin(-1)]
    ambiguous = costs.eq(costs.amin(-1, keepdim=True)).sum(-1) > 1
    winner[ambiguous] = 0
    direction = (winner.sign() == torch.where(commands[:, 3:] == 3, 1, -1)).float()

    def tv(t):
        return t.diff(dim=-1).abs().mean(dims) + t.diff(dim=-2).abs().mean(dims)

    out = [
        err.mean(1),
        -10 * ((y - gt) ** 2).mean((1, 2, 3, 4)).clamp_min(1e-12).log10(),
        (dy - dg).abs().mean(dims).mean(1),
        err[:, -1],
        dy.abs().mean(dims).mean(1) / dg.abs().mean(dims).mean(1),
        direction.mean(1),
        tv(y).mean(1) / tv(gt).mean(1),
    ]
    return torch.stack(out, dim=1).numpy(), err.numpy()


def summarize(rows):
    summary = {}
    for path in ("return", "straight"):
        s = {}
        bootstrap = np.random.default_rng(917).integers(0, 64, (10000, 64))
        for key in METRICS:

            def values(name):
                x = np.array([r[key] for r in rows if r["path"] == path and r["model"] == name])
                return x.reshape(len(SEEDS), 64).mean(axis=0)

            stats = {name: float(values(name).mean()) for name in NAMES}
            for ref in ("base", "shift", "copy", "reversed"):
                diff = values("lora") - values(ref)
                stats["lora_minus_" + ref] = [
                    float(diff.mean()),
                    *np.quantile(diff[bootstrap].mean(1), [0.025, 0.975]).tolist(),
                ]
            s[key] = stats
        summary[path] = s
    return summary


def main():
    torch.set_num_threads(4)
    dev = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    learned = {"base": load_net().to(dev), "lora": load_net(ROOT / "best.pt").to(dev)}
    rows = []
    print("Evaluation on", dev, flush=True)
    for path in ("return", "straight"):
        frames, a = dataset("test", path)
        v = frames.float() / 255
        if path == "return":
            assert torch.equal(v[:, 3], v[:, -1])
        plain = {"copy": v[:, 3:4].expand_as(v[:, 4:]), "shift": shift(v[:, 3], a)}
        for seed in SEEDS:
            z = torch.randn(len(v), 12, 3, 64, 64, generator=torch.Generator().manual_seed(seed))
            saved = {"truth": frames, "actions": a}
            for name in NAMES:
                if name in plain:
                    y = plain[name]
                else:
                    acts = a.clone()
                    if name == "reversed":
                        acts[:, 3:] = 7 - acts[:, 3:]
                    net = learned["base" if name == "base" else "lora"]
                    chunks = []
                    for ctx, cmd, noise in zip(v[:, :4].split(8), acts.split(8), z.split(8)):
                        pred = rollout(net, (ctx * 2 - 1).to(dev), cmd.to(dev), noise.to(dev))
                        chunks.append(pred.cpu())
                    y = (torch.cat(chunks) + 1).div(2).clamp(0, 1)
                metrics, curve = score(y, v, a)
                assert np.isfinite(metrics).all()
                for i, (m, c) in enumerate(zip(metrics, curve)):
                    rows.append(
                        dict(
                            path=path,
                            model=name,
                            noise=seed,
                            scene=SPLITS["test"][0] + i,
                            **dict(zip(METRICS, m.tolist())),
                            **{f"f{j + 1}": float(e) for j, e in enumerate(c)},
                        )
                    )
                if seed == SEEDS[0]:
                    saved[name] = (y * 255).round().byte()
                print(path, seed, name, metrics.mean(0).round(4), flush=True)
            if seed == SEEDS[0]:
                np.savez_compressed(
                    ROOT / (path + ".npz"), **{k: t.numpy() for k, t in saved.items()}
                )
    out = summarize(rows)
    with (ROOT / "per_scene.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
