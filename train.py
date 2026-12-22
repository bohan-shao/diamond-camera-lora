import json
import platform
import random
import time
from pathlib import Path

import torch

from model import SHA, adapter, build, loss, rollout
from scenes import SPLITS, dataset

RUN = Path("results")
BATCH = 6
STEPS = 1500
SEED = 20261221
RANK = 8


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    random.seed(SEED)
    dev = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    RUN.mkdir(exist_ok=True)
    x, a = dataset("train")
    val, va = dataset("val")
    noise = torch.randn(len(val), 12, 3, 64, 64, generator=torch.Generator().manual_seed(776))
    net = build(RANK).to(dev)
    opt_params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(opt_params, lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.002, total_steps=STEPS, pct_start=0.06, cycle_momentum=False
    )
    info = dict(
        seed=SEED,
        rank=RANK,
        batch=BATCH,
        steps=STEPS,
        device=dev,
        torch=str(torch.__version__),
        platform=platform.platform(),
        splits=SPLITS,
        base_sha256=SHA,
        trainable=sum(p.numel() for p in opt_params),
        base=sum(p.numel() for p in net.parameters() if not p.requires_grad),
    )
    print(info, flush=True)
    (RUN / "config.json").write_text(json.dumps(info, indent=2))
    start = time.time()
    best = float("inf")
    gen = torch.Generator().manual_seed(512)
    logs = []
    total = []
    for step in range(1, STEPS + 1):
        rows = torch.randint(len(x), (BATCH,), generator=gen)
        cols = torch.randint(12, (BATCH, 1), generator=gen) + torch.arange(5)
        clip = x[rows[:, None], cols].float().div(127.5).sub(1).to(dev)
        act = a[rows[:, None], cols[:, :4]].to(dev)
        opt.zero_grad(set_to_none=True)
        l = loss(net, clip, act)
        l.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
        opt.step()
        sched.step()
        total.append(l.detach())
        if step % 50 == 0:
            mean = torch.stack(total).mean().item()
            total.clear()
            assert 0 <= mean < 1000
            row = dict(step=step, loss=mean, lr=opt.param_groups[0]["lr"])
            if step % 300 == 0:
                net.eval()
                err = []
                for v, acts, z in zip(val.split(BATCH), va.split(BATCH), noise.split(BATCH)):
                    y = rollout(
                        net, (v[:, :4].float() / 127.5 - 1).to(dev), acts.to(dev), z.to(dev)
                    ).cpu()
                    err.append(((y + 1) / 2 - v[:, 4:].float() / 255).abs().mean())
                row["val_mae"] = score = torch.stack(err).mean().item()
                if score < best:
                    best = score
                    torch.save(
                        {"step": step, "rank": RANK, "adapter": adapter(net)}, RUN / "best.pt"
                    )
                net.train()
            row["seconds"] = round(time.time() - start, 2)
            print(row, flush=True)
            logs.append(row)
            (RUN / "training.json").write_text(json.dumps(logs, indent=2))
    print("Best validation MAE", best)


if __name__ == "__main__":
    main()
