import torch
import torch.nn.functional as F
from torch import nn

from utils.toolkit import one_hot


class TaskModulation(nn.Module):
    def __init__(self, embed_dim, bottleneck_dim, modulation_scale):
        super().__init__()
        self.bottleneck_dim = int(bottleneck_dim)
        self.modulation_scale = float(modulation_scale)
        self.C = nn.Parameter(torch.zeros(2 * self.bottleneck_dim, int(embed_dim)))

    def forward(self, task_response):
        u, v = F.linear(task_response.float().unsqueeze(0), self.C).squeeze(0).chunk(2, dim=-1)
        gamma = 1.0 + self.modulation_scale * torch.tanh(u)
        beta = self.modulation_scale * torch.tanh(v)
        return gamma, beta


class ModulatedBottleneckAdapter(nn.Module):
    def __init__(self, embed_dim, bottleneck_dim, adapter_scale):
        super().__init__()
        self.down = nn.Linear(int(embed_dim), int(bottleneck_dim))
        self.up = nn.Linear(int(bottleneck_dim), int(embed_dim))
        self.adapter_scale = float(adapter_scale)
        nn.init.normal_(self.up.weight, std=1e-3)
        nn.init.zeros_(self.up.bias)

    def forward(self, z, gamma, beta):
        u = F.gelu(self.down(z.float()))
        u = gamma.unsqueeze(0) * u + beta.unsqueeze(0)
        delta = self.up(u).to(z.dtype)
        return self.adapter_scale * delta


class TextToVisual(nn.Module):
    def __init__(self, cfg, embed_dim):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.bottleneck_dim = int(cfg["bottleneck_dim"])
        self.adapter_scale = float(cfg["adapter_scale"])
        self.modulation = TaskModulation(self.embed_dim, self.bottleneck_dim, cfg["modulation_scale"])
        self.adapters = nn.ModuleList()
        self.register_buffer("gamma_cache", torch.zeros(0, self.bottleneck_dim))
        self.register_buffer("beta_cache", torch.zeros(0, self.bottleneck_dim))
        self.register_buffer("cache_ready", torch.zeros(0, dtype=torch.bool))

    def add_task(self):
        if len(self.adapters):
            for p in self.adapters[-1].parameters():
                p.requires_grad_(False)
                p.grad = None
        device = self.gamma_cache.device
        adapter = ModulatedBottleneckAdapter(
            self.embed_dim, self.bottleneck_dim, self.adapter_scale
        )
        self.adapters.append(adapter.to(device))
        self.gamma_cache = torch.cat([self.gamma_cache, torch.ones(1, self.bottleneck_dim, device=device)])
        self.beta_cache = torch.cat([self.beta_cache, torch.zeros(1, self.bottleneck_dim, device=device)])
        self.cache_ready = torch.cat(
            [self.cache_ready, torch.zeros(1, dtype=torch.bool, device=device)]
        )

    def current_params(self):
        params = list(self.adapters[-1].parameters())
        params.extend(self.modulation.parameters())
        return params

    def modulate(self, task_response):
        return self.modulation(task_response)

    def is_ready(self, task_id):
        return bool(self.cache_ready[task_id])

    def cached(self, task_id):
        return self.gamma_cache[task_id], self.beta_cache[task_id]

    @torch.no_grad()
    def set_cache(self, task_id, gamma, beta):
        self.gamma_cache[task_id].copy_(gamma.detach().float().reshape(-1))
        self.beta_cache[task_id].copy_(beta.detach().float().reshape(-1))
        self.cache_ready[task_id].fill_(True)

    def adapted(self, z, modulations):
        out = None
        for adapter, (gamma, beta) in zip(self.adapters, modulations):
            delta = adapter(z, gamma, beta)
            out = delta if out is None else out + delta
        return out


class AuxiliaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("G", torch.empty(0))
        self.register_buffer("Q", torch.empty(0))
        self.register_buffer("W", torch.empty(0))

    @staticmethod
    def normal_equations(features, labels, total_classes):
        features = features.float()
        targets = one_hot(labels, total_classes)
        return features.T @ features, features.T @ targets

    @staticmethod
    def solve(gram, cross, auxiliary_lambda):
        system = gram.clone()
        system.diagonal().add_(auxiliary_lambda)
        return torch.linalg.solve(system, cross).T

    def select_lambda(self, features, labels, val_features, val_labels, total_classes, candidates):
        gram, cross = self.normal_equations(features, labels, total_classes)
        if val_features is None:
            val_features, val_labels = features, labels
        targets = one_hot(val_labels, total_classes)
        best_mse = float("inf")
        best_lambda = None
        for auxiliary_lambda in candidates:
            weights = self.solve(gram, cross, auxiliary_lambda)
            mse = F.mse_loss(val_features @ weights.T, targets).item()
            if mse <= best_mse:
                best_lambda, best_mse = auxiliary_lambda, mse
        if best_lambda is None:
            raise RuntimeError("Auxiliary validation produced no usable solution.")
        return best_lambda

    def update(self, features, labels, total_classes, auxiliary_lambda):
        gram, cross = self.normal_equations(features, labels, total_classes)
        if self.G.numel() == 0:
            self.G, self.Q = gram, cross
        else:
            self.G.add_(gram)
            self.Q = F.pad(self.Q, (0, total_classes - self.Q.shape[1]))
            self.Q.add_(cross)
        self.W = self.solve(self.G, self.Q, auxiliary_lambda)

    def forward(self, features):
        return F.linear(features.float(), self.W)
