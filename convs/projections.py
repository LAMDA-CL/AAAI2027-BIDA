import math

import torch
from torch import nn
import torch.nn.functional as F

class SharedVisualMapping(nn.Module):
    def __init__(self, visual, out_dim):
        super().__init__()
        in_dim = int(visual.ln_post.weight.shape[0])
        self.B = nn.Parameter(torch.empty(int(out_dim), in_dim))
        with torch.no_grad():
            source = getattr(visual, "proj", None)
            if source is not None and tuple(source.shape) == (in_dim, int(out_dim)):
                self.B.copy_(source.t().float())
            elif source is not None and tuple(source.shape) == (int(out_dim), in_dim):
                self.B.copy_(source.float())
            else:
                nn.init.normal_(self.B, std=in_dim**-0.5)

    def forward(self, means):
        return F.linear(means.float(), self.B)


class AuxiliaryProjector(nn.Module):
    def __init__(self, in_dim, proj_dim, seed=1993):
        super().__init__()
        self.in_dim = int(in_dim)
        self.proj_dim = int(proj_dim)
        gen = torch.Generator()
        gen.manual_seed(int(seed))
        weight = torch.randn(self.in_dim, self.proj_dim, generator=gen)
        weight = weight / math.sqrt(float(self.in_dim))
        self.register_buffer("weight", weight)

    def forward(self, features):
        return F.relu(features.float() @ self.weight)


class MomentProjector(nn.Module):
    def __init__(self, dim, epsilon):
        super().__init__()
        self.dim = int(dim)
        self.epsilon = float(epsilon)
        self.register_buffer("moment", torch.zeros(self.dim, self.dim, dtype=torch.float64))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("basis", torch.zeros(self.dim, 0))

    @torch.no_grad()
    def update(self, inputs):
        if inputs.numel() == 0:
            return
        inputs = inputs.detach().double()
        n = int(inputs.shape[1])
        moment = (self.moment * self.count).add_(inputs @ inputs.T).div_(self.count + n)
        self.moment.copy_(moment)
        self.count += n

    @torch.no_grad()
    def rebuild(self):
        evals, evecs = torch.linalg.eigh(self.moment)
        evals, evecs = evals.flip(0), evecs.flip(1)
        positive = evals.clamp_min(0)
        total = float(positive.sum())
        if total <= 0:
            self.basis = torch.zeros(self.dim, 0, device=self.basis.device)
            return
        cumulative = torch.cumsum(positive, 0) / total
        threshold = torch.tensor(self.epsilon, dtype=cumulative.dtype, device=cumulative.device)
        rank = int(torch.searchsorted(cumulative, threshold).item()) + 1
        rank = min(rank, self.dim - 1)
        self.basis = evecs[:, :rank].to(torch.float32).to(self.basis.device).contiguous()

    @torch.no_grad()
    def project_update(self, delta):
        basis = self.basis
        if basis.shape[1] == 0:
            return delta
        return delta - (delta @ basis) @ basis.T


@torch.no_grad()
def step_with_protection(optimizer, protected):
    before = [p.detach().clone() for p, _ in protected]
    optimizer.step()
    for (param, projector), b in zip(protected, before):
        raw = param.detach() - b
        projected = projector.project_update(raw)
        param.copy_(b + projected)
