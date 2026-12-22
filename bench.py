import time

import torch

from model import build, loss

torch.set_num_threads(4)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(dev, flush=True)
net = build(8).to(dev)
print(
    sum(p.numel() for p in net.parameters()),
    sum(p.numel() for p in net.parameters() if p.requires_grad),
)
for b in (4, 12):
    x = torch.randn(b, 5, 3, 64, 64, device=dev)
    a = torch.randint(3, 5, (b, 4), device=dev)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.002)
    for i in range(12):
        opt.zero_grad(set_to_none=True)
        l = loss(net, x, a)
        l.backward()
        opt.step()
        if i == 2:
            print(l.item(), flush=True)
            t = time.time()
    print(b, l.item(), (time.time() - t) / 9, flush=True)
