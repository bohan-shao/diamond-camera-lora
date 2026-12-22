"""Cross-device replication. Run only on an allocated GPU compute node."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import train
from evaluate import METRICS, SEEDS, load_net, score
from model import rollout
from scenes import dataset


def fingerprint():
    hashes = {}
    for split, route in [
        ("train", "return"),
        ("val", "return"),
        ("test", "return"),
        ("test", "straight"),
    ]:
        x, a = dataset(split, route)
        h = hashlib.sha256(x.numpy().tobytes())
        h.update(a.numpy().tobytes())
        hashes[split + "_" + route] = h.hexdigest()
    return hashes


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name())
    stamp = fingerprint()
    print(stamp)
    assert stamp == json.loads(Path("data_sha256.json").read_text()), "Different generated scenes"
    for seed in (81, 1729):
        train.SEED = seed
        out = train.RUN = Path("replications") / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        train.main()
        model = load_net(out / "best.pt").to("cuda")
        rows = []
        for path in ("return", "straight"):
            v, a = dataset("test", path)
            v = v.float() / 255
            for noise in SEEDS:
                z = torch.randn(
                    len(v), 12, 3, 64, 64, generator=torch.Generator().manual_seed(noise)
                )
                pred = torch.cat(
                    [
                        rollout(model, (ctx * 2 - 1).cuda(), cmd.cuda(), n.cuda()).cpu()
                        for ctx, cmd, n in zip(v[:, :4].split(16), a.split(16), z.split(16))
                    ]
                )
                m, _ = score(((pred + 1) / 2).clamp(0, 1), v, a)
                print(path, noise, m.mean(0))
                assert np.isfinite(m).all()
                rows.extend(
                    dict(
                        path=path, noise=noise, scene=30000 + i, **dict(zip(METRICS, row.tolist()))
                    )
                    for i, row in enumerate(m)
                )
        with (out / "per_scene.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print("REPLICATIONS_COMPLETE")


if __name__ == "__main__":
    main()
