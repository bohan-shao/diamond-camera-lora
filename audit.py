"""Audit saved data and aggregate independently of evaluation tensors."""

import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from evaluate import METRICS, NAMES, ROOT, SEEDS, load_net


def read_rows(directory):
    rows = list(csv.DictReader((directory / "per_scene.csv").open()))
    keys = {(r["path"], r.get("model", "lora"), int(r["scene"]), int(r["noise"])) for r in rows}
    methods = NAMES if directory == ROOT else ["lora"]
    assert len(keys) == len(rows)
    assert keys == {
        (p, n, s, z)
        for p in ("return", "straight")
        for n in methods
        for s in range(30000, 30064)
        for z in SEEDS
    }
    ck = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    history = json.loads((directory / "training.json").read_text())
    best = min((r["val_mae"], r["step"]) for r in history if "val_mae" in r)
    assert ck["step"] == best[1] and history[-1]["step"] == 1500
    assert all(torch.isfinite(x).all() for x in ck["adapter"].values())
    assert sum(x.numel() for x in ck["adapter"].values()) == 115601
    load_net(directory / "best.pt")
    return rows


def main():
    torch.set_num_threads(4)
    summary = json.loads((ROOT / "summary.json").read_text())
    primary = read_rows(ROOT)
    for route in ("return", "straight"):
        with np.load(ROOT / (route + ".npz")) as d:
            raw = dict(d)
        gt = raw["truth"][:, 4:].astype(np.float32) / 255
        start = raw["truth"][:, 3:4].astype(np.float32) / 255
        for method in NAMES:
            sub = [r for r in primary if r["model"] == method and r["path"] == route]
            for key in METRICS:
                assert (
                    abs(statistics.mean(float(r[key]) for r in sub) - summary[route][key][method])
                    < 1e-6
                )
            pred = raw[method].astype(np.float32) / 255
            errors = np.abs(pred - gt).mean((2, 3, 4))
            dt = np.diff(pred, axis=1, prepend=start) - np.diff(gt, axis=1, prepend=start)
            for r in sub:
                if int(r["noise"]) != 713:
                    continue
                i = int(r["scene"]) - 30000
                assert np.allclose(errors[i], [float(r[f"f{t}"]) for t in range(1, 13)], atol=2e-6)
                assert abs(np.abs(dt[i]).mean() - float(r["delta_mae"])) < 2e-6
    runs = []
    for directory in [ROOT, Path("replications/81"), Path("replications/1729")]:
        rows = primary if directory == ROOT else read_rows(directory)
        config = json.loads((directory / "config.json").read_text())
        for path in ["return", "straight"]:
            entries = [r for r in rows if r.get("model", "lora") == "lora" and r["path"] == path]
            means = {k: statistics.mean(float(r[k]) for r in entries) for k in METRICS}
            runs.append(dict(seed=config["seed"], device=config["device"], path=path, **means))
            print(runs[-1])
    (ROOT / "runs.json").write_text(json.dumps(runs, indent=2))
    print(
        "PASS: all scene IDs, seed combinations, checkpoint selection, archive pixels, temporal differences and summary means."
    )


if __name__ == "__main__":
    main()
