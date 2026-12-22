"""Offline HTML viewer with pixel-exact PNG strips for every scene, first noise seed."""

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

root = Path("results")
names = ["truth", "base", "lora", "shift", "copy", "reversed"]
atlases = {}
for path in ("return", "straight"):
    with np.load(root / (path + ".npz")) as data:
        x = dict(data)
    atlases[path] = []
    for i in range(64):
        strips = []
        for name in names:
            frames = (
                x["truth"][i, 3:]
                if name == "truth"
                else np.concatenate((x["truth"][i, 3:4], x[name][i]))
            )
            strips.append(np.concatenate(frames.transpose(0, 2, 3, 1), axis=1))
        buf = io.BytesIO()
        Image.fromarray(np.concatenate(strips)).save(buf, format="PNG")
        atlases[path].append(base64.b64encode(buf.getvalue()).decode())
rows = list(csv.DictReader((root / "per_scene.csv").open()))
curves = {
    p: {
        name: np.mean(
            [
                [float(row["f" + str(t)]) for t in range(1, 13)]
                for row in rows
                if row["path"] == p and row["model"] == name
            ],
            axis=0,
        ).tolist()
        for name in names[1:]
    }
    for p in atlases
}
html = (
    Path("viewer.html")
    .read_text()
    .replace("__SCORES__", (root / "summary.json").read_text())
    .replace("__CURVES__", json.dumps(curves))
    .replace("__FRAMES__", json.dumps(atlases))
)
(root / "report.html").write_text(html)
