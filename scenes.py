"""Original 64x64 side-scrolling skyline, three depths with exact camera returns."""

import numpy as np
import torch
from PIL import Image, ImageDraw

SPLITS = {"train": (10000, 512), "val": (20000, 24), "test": (30000, 64)}
HORIZON = 12
PALETTES = [
    ("20204a", "fa8765", "ffdd89", "804876", "422961", "1b193e", "ffbb73", "79ecda"),
    ("112458", "6ecdd2", "fff5bf", "366587", "223461", "101b3d", "63cfd4", "ff997e"),
    ("2b1654", "f6709b", "fff6c4", "87436d", "43245e", "221744", "fa9977", "91e7fa"),
    ("172442", "8ea4e8", "d1f5ff", "5c699d", "353960", "15172c", "ffd466", "69d0da"),
]


def layers(seed):
    rng = np.random.default_rng(seed)
    r = rng.integers
    colors = ["#" + s for s in PALETTES[r(4)]]
    top, bot, sun, far, mid, front, lit, neon = colors
    sky = Image.new("RGB", (144, 64))
    d = ImageDraw.Draw(sky)
    for i, row in enumerate(np.linspace(bytes_to_rgb(top), bytes_to_rgb(bot), 44)):
        d.line((0, i, 143, i), fill=tuple(row.astype(int)))
    d.rectangle((0, 44, 143, 63), fill=bot)
    for _ in range(49):
        d.point((r(144), r(2, 22)), fill=sun)
    x, y, rad = r(52, 92), r(11, 23), r(5, 11)
    d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=sun)
    for _ in range(8):
        x, y = r(144), r(18, 33)
        d.line((x, y, x + r(4, 14), y), fill=bot)
    layers = [np.array(sky)]
    for idx, tone in enumerate([far, mid, front]):
        im = Image.new("RGB", (144, 64))
        d = ImageDraw.Draw(im)
        x = 0
        while x < 144:
            w = int(r(5, 13) + idx * 2)
            y = int(r(24, 40) + 9 * idx)
            d.rectangle((x, y, x + w, 63), fill=tone)
            if r(3) == 0:
                d.rectangle((x + 2, y - 2, x + w - 3, y), fill=tone)
                d.line((x + 3, y - 6, x + 3, y - 1), fill=tone)
                d.point((x + 3, y - 6), fill=lit)
            if idx:
                if r(4) == 0:
                    d.line((x + 1, y + 1, x + w - 2, y + 1), fill=neon)
                for yy in range(y + 3, 64, 4):
                    for xx in range(x + 2, x + w - 1, 3):
                        if r(5) < 2:
                            d.line((xx, yy, xx + 1, yy), fill=lit if r(4) else neon)
            x += w + 1
        layers.append(np.array(im))
    return layers


def bytes_to_rgb(s):
    return list(bytes.fromhex(s[1:]))


def render(seed, moves):
    bg, far, mid, near = layers(seed)
    frames = []
    for p in np.r_[0, np.cumsum(moves)]:
        img = bg[:, 40:104].copy()
        for layer, shift in ((far, p), (mid, p), (near, 2 * p)):
            v = layer[:, 40 + shift : 104 + shift]
            mask = v[:, :, 0] != 0
            img[mask] = v[mask]
        frames.append(img)
    return np.stack(frames)


def dataset(split, path="return"):
    start, n = SPLITS[split]
    frames, commands = [], []
    for j in range(n):
        seed = start + j
        direction = 1 if j % 2 == 0 else -1
        if split == "train":
            rng = np.random.default_rng(seed + 100000)
            moves = direction * np.cumprod(np.where(rng.random(15) < 0.2, -1, 1))
        elif path == "return":
            moves = direction * np.array([1] * 9 + [-1] * 6)
        elif path == "straight":
            moves = direction * np.ones(15, dtype=int)
        else:
            raise ValueError(path)
        frames.append(render(seed, moves))
        commands.append(np.where(moves > 0, 3, 4))
    return torch.from_numpy(np.stack(frames)).permute(0, 1, 4, 2, 3).contiguous(), torch.from_numpy(
        np.stack(commands)
    ).long()
