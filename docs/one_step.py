# One Adam step on the notebook's QNetwork (1536-d, like OpenAI embeddings), random unit vectors.
import torch, torch.nn as nn
torch.manual_seed(0)
n = lambda: torch.nn.functional.normalize(torch.randn(1536), dim=0)
net = nn.Sequential(nn.Linear(3072, 512), nn.ReLU(), nn.Linear(512, 1), nn.Sigmoid())
opt = torch.optim.Adam(net.parameters(), lr=0.01); bce = nn.BCELoss()
Q = lambda s, c: net(torch.cat([s, c])).item()
s, c = n(), n()                 # trained pair: question + its own case
s2, c2 = n(), n()               # an unrelated question + case
print("params", sum(p.numel() for p in net.parameters()))
for r in (0.0, 1.0, 1.0):
    before, other = Q(s, c), Q(s2, c2)
    opt.zero_grad(); q = net(torch.cat([s, c])).squeeze()
    loss = bce(q, torch.tensor(r)); loss.backward()
    w = net[2].weight; g = w.grad.clone(); w0 = w.detach().clone(); opt.step()
    print(f"r={r}: Q {before:.3f}->{Q(s,c):.3f} | unrelated pair {other:.3f}->{Q(s2,c2):.3f} | loss {loss.item():.3f} | dL/dz=Q-r={before-r:+.3f} | max|Δw| {(w-w0).abs().max():.4f}")
