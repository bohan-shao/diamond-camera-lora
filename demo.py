"""Build an MP4 from saved rollouts. No interpolation, retouching or smoothing."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("results")


def font(size, bold=False):
    files = [
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
    ]
    for f in files:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def panel(data, idx, t, path):
    im = Image.new("RGB", (1280, 576), "#0b1424")
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=18, color="#e4edf7", bold=False):
        d.text((x, y), s, font=font(size, bold), fill=color)

    label(40, 25, "DIAMOND   /   CAMERA CONTROL", 17, "#6fdcc7", True)
    label(40, 56, "Pan and return" if path == "return" else "Continuous pan", 34, bold=True)
    label(895, 28, f"SCENE   {idx + 30000}       NOISE   713", 16, "#95abc9", True)
    cmd = data["actions"][idx, t + 2] if t else 0
    direction = {3: "RIGHT", 4: "LEFT", 0: "CONTEXT"}[int(cmd)]
    label(895, 64, f"Frame {t:02d} / 12     {direction}", 24, bold=True)
    for j, (key, title) in enumerate(
        [
            ("truth", "Ground truth"),
            ("base", "Pretrained"),
            ("lora", "LoRA"),
            ("shift", "1 px shift"),
        ]
    ):
        x = 40 + 304 * j
        accent = "#6fdcc7" if j == 2 else "#e4edf7"
        label(x, 131, title, 21, accent, True)
        frame = data["truth"][idx, 3 + t] if t == 0 or j == 0 else data[key][idx, t - 1]
        tile = Image.fromarray(frame.transpose(1, 2, 0)).resize((288, 288), 0)
        im.paste(tile, (x, 172))
        if j and t:
            mae = np.abs(frame.astype(float) - data["truth"][idx, t + 3]).mean() / 255
            label(x, 478, f"MAE   {mae:.4f}", 18, accent)
        elif not j:
            label(x, 478, "Reference", 18, "#95abc9")
    for k in range(12):
        d.rectangle((40 + 101 * k, 537, 129 + 101 * k, 542), fill="#6fdcc7" if k < t else "#2d4059")
    return im


def main():
    w = cv2.VideoWriter(
        str(ROOT / "comparison.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 24, (1280, 576)
    )
    if not w.isOpened():
        raise RuntimeError("Install an OpenCV build with H.264 encoding")
    total = 0
    for path in ("return", "straight"):
        with np.load(ROOT / (path + ".npz")) as archive:
            data = dict(archive)
        for idx in (0, 1, 2):
            for t in range(13):
                im = panel(data, idx, t, path)
                if path == "return" and idx == 0 and t == 6:
                    im.save(ROOT / "comparison.png")
                arr = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
                for _ in range(12 if t in (0, 12) else 5):
                    w.write(arr)
                    total += 1
    w.release()
    reader = cv2.VideoCapture(str(ROOT / "comparison.mp4"))
    frames = 0
    while reader.read()[0]:
        frames += 1
    reader.release()
    assert total == frames
    print("Decoded frames:", frames, "seconds:", frames / 24)


if __name__ == "__main__":
    main()
