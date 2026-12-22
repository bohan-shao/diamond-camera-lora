"""Post-hoc temporal diagnostic for saved rollouts (noise seed 713 only)."""

import csv
from pathlib import Path

import numpy as np

from scenes import SPLITS, layers

ROOT = Path("results")


def correspondence(seed, cmd):
    _, far, mid, near = layers(seed)
    moves = np.where(cmd == 3, 1, -1)
    tags = []
    # Both distant and middle buildings move by one and never occlude one another dynamically.
    for p in np.r_[0, moves.cumsum()][3:]:
        mask = (mid[:, 40 + p : 104 + p, 0] != 0) | (far[:, 40 + p : 104 + p, 0] != 0)
        tags.append(np.where(near[:, 40 + 2 * p : 104 + 2 * p, 0] != 0, 2, mask.astype(int)))
    tag = np.stack(tags)
    src_x = np.arange(64) + tag[1:] * moves[3:, None, None]
    src = src_x.clip(0, 63)
    visible = (src_x == src) & (np.take_along_axis(tag[:-1], src, axis=2) == tag[1:])
    return src, visible, tag[1:]


def main():
    rows = []
    for path in ("return", "straight"):
        if not (ROOT / (path + ".npz")).exists():
            continue
        with np.load(ROOT / (path + ".npz")) as data:
            x = dict(data)
        methods = ["truth", "base", "lora", "reversed", "shift", "copy"]
        for i in range(len(x["truth"])):
            seed = SPLITS["test"][0] + i
            src, visible, layer = correspondence(seed, x["actions"][i])
            first = x["truth"][i, 3:4]
            for name in methods:
                seq = x["truth"][i, 3:] if name == "truth" else np.concatenate((first, x[name][i]))
                prev = np.take_along_axis(seq[:-1], src[:, None], axis=3)
                d = np.abs(seq[1:].astype(float) - prev).mean(1) / 255
                if name == "truth":
                    assert d[visible].max() == 0
                rows.append(
                    dict(
                        path=path,
                        model=name,
                        scene=seed,
                        warp_mae=d[visible].mean(),
                        coverage=visible.mean(),
                        **{
                            key: d[visible & (layer == k)].mean()
                            for k, key in enumerate(["sky", "mid", "near"])
                        },
                    )
                )
        for name in methods:
            sub = [r for r in rows if r["path"] == path and r["model"] == name]
            print(
                path,
                name,
                {
                    k: round(float(np.mean([r[k] for r in sub])), 6)
                    for k in ["warp_mae", "sky", "mid", "near", "coverage"]
                },
            )
    with (ROOT / "flow.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
