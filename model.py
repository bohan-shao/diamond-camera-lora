"""EDM training and sampling following DIAMOND (see diamond/LICENSE)."""

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parametrize

from diamond.diffusion.inner_model import InnerModel, InnerModelConfig

WEIGHTS = Path("weights/ChopperCommand.pt")
SHA = "f47785b7c746baa041a136cd49786766256a1b492b94e7745fa24fce40ccf4b5"
URL = (
    "https://huggingface.co/eloialonso/diamond/resolve/"
    "5d4abca9af6ab1b3ab1c6fc228cacb7281130f7f/atari_100k/models/ChopperCommand.pt"
)


class LoRA(nn.Module):
    """Delta W = BA (alpha = rank). Flatten input channels and kernel axes."""

    def __init__(self, w, rank):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, w[0].numel()))
        self.b = nn.Parameter(torch.zeros(w.shape[0], rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, w):
        return w + (self.b @ self.a).reshape_as(w)


def build(rank=0):
    if not WEIGHTS.exists():
        import urllib.request

        WEIGHTS.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, WEIGHTS)
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected checkpoint hash")
    raw = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    prefix = "denoiser.inner_model."
    net = InnerModel(InnerModelConfig(3, 4, 256, [2] * 4, [64] * 4, [0] * 4, 18))
    net.load_state_dict(
        {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}, strict=True
    )
    net.requires_grad_(False)
    if rank:
        for name, layer in list(net.named_modules()):
            if name.startswith(
                (
                    "conv_in",
                    "conv_out",
                    "act_emb.0",
                    "cond_proj.",
                    "unet.d_blocks.0.",
                    "unet.u_blocks.3.",
                )
            ):
                if isinstance(layer, (nn.Conv2d, nn.Linear, nn.Embedding)):
                    parametrize.register_parametrization(
                        layer, "weight", LoRA(layer.weight, min(rank, layer.weight.size(0)))
                    )
    return net


def adapter(net):
    return {k: v.detach().cpu().clone() for k, v in net.named_parameters() if v.requires_grad}


def merge(net):
    for mod in list(net.modules()):
        if parametrize.is_parametrized(mod, "weight"):
            parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
    return net.eval()


def coeff(s):
    effective = (s.square() + 0.09).sqrt()
    cin = (effective.square() + 0.25).rsqrt()
    skip = 0.25 * cin.square()
    return cin, skip, effective * skip.sqrt(), effective.flatten().log() / 4


def loss(net, clip, actions):
    x = clip[:, 4]
    shape = (len(x), 1, 1, 1)
    s = (torch.randn(shape, device=x.device) * 1.2 - 0.4).exp().clamp(0.002, 20)
    noisy = x + torch.randn_like(x) * s + 0.3 * torch.randn(len(x), 3, 1, 1, device=x.device)
    cin, skip, out, t = coeff(s)
    pred = net(noisy * cin, t, clip[:, :4].flatten(1, 2) * 2, actions)
    return (pred - (x - skip * noisy) / out).square().mean()


@torch.no_grad()
def rollout(net, context, actions, noise):
    """4-frame warm start. Only model-generated frames enter the subsequent history."""
    sigmas = torch.linspace(5 ** (1 / 7), 0.002 ** (1 / 7), 3, device=context.device) ** 7
    schedule = [
        (coeff(s.reshape(1, 1, 1, 1)), n / s) for s, n in zip(sigmas, sigmas.tolist()[1:] + [0.0])
    ]
    y = [*context.unbind(1)]
    for i, x in enumerate(noise.unbind(1)):
        obs = torch.cat(y[-4:], dim=1) * 2
        for (cin, skip, out, t), ratio in schedule:
            pred = net(x * cin, t, obs, actions[:, i : i + 4])
            clean = ((x * skip + pred * out).clamp(-1, 1).add(1) * 127.5).floor() / 127.5 - 1
            x = clean + (x - clean) * ratio
        y.append(x)
    return torch.stack(y[4:], dim=1)
