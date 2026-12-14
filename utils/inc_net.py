import logging

import open_clip
import torch
from torch import nn
import torch.nn.functional as F

from convs.linears import AuxiliaryClassifier, TextToVisual
from convs.projections import AuxiliaryProjector, MomentProjector, SharedVisualMapping
from utils.ops import TextPath, VisualEvidence, normalize_layers


def load_backbone(name="ViT-B-16", pretrained="laion400m_e32"):
    model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(name)
    model.out_dim = int(model.text_projection.shape[-1])
    return model, tokenizer


class BidaNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.seed = int(cfg["seed"])
        model, tokenizer = load_backbone(cfg["backbone"], cfg["backbone_pretrained"])
        self.model = model
        self.tokenizer = tokenizer
        self.text_forward_rows = int(cfg["text_forward_rows"])
        self._text_token_cache = {}
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()
        self._cur_task = -1
        self.d_vision = int(model.visual.ln_post.weight.shape[0])
        self.d_text = int(model.out_dim)
        text_width = int(model.token_embedding.embedding_dim)
        if text_width != self.d_text:
            raise ValueError(
                f"Prompt tokens have width {self.d_text} but the text transformer "
                f"expects {text_width}."
            )
        self.layers = normalize_layers(cfg["text_prompt_layers"], len(model.transformer.resblocks))
        self.num_tokens = int(cfg["num_visual_tokens"])

        self.v2t = SharedVisualMapping(model.visual, self.d_text)
        self.evidence = VisualEvidence(model.visual, self.layers, self.num_tokens)
        self.t2v = TextToVisual(cfg, self.d_text)
        self.text = TextPath(model, self.layers, self.num_tokens)
        self.gp_B = MomentProjector(self.d_vision, cfg["gp_epsilon"])
        self.gp_C = MomentProjector(self.d_text, cfg["gp_epsilon"])

        self.register_buffer(
            "visual_means", torch.zeros(0, len(self.layers), self.num_tokens, self.d_vision)
        )
        self.register_buffer("task_sizes", torch.zeros(0, dtype=torch.long))
        self.register_buffer("t2v_class_responses", torch.zeros(0, self.d_text))
        self.register_buffer("cached_text_prototypes", torch.zeros(0, self.d_text))
        self.register_buffer("replay_means", torch.zeros(0, self.d_text))
        self.register_buffer("replay_covs", torch.zeros(0, self.d_text, self.d_text))
        self.register_buffer("auxiliary_gamma", torch.zeros(self.t2v.bottleneck_dim))
        self.register_buffer("auxiliary_beta", torch.zeros(self.t2v.bottleneck_dim))
        self.register_buffer("auxiliary_snapshot_ready", torch.zeros((), dtype=torch.bool))

        self.aux = float(cfg["aux"])
        self.auxiliary_lambdas = torch.logspace(-4, 8, steps=13).tolist()
        self.val_ratio = float(cfg["val_ratio"])
        self.auxiliary_feat_dim = 16384
        self.auxiliary_projector = AuxiliaryProjector(
            self.d_vision + self.d_text, self.auxiliary_feat_dim, seed=self.seed
        )
        self.auxiliary = AuxiliaryClassifier()
        self.selected_auxiliary_lambda = self.auxiliary_lambdas[0]

    @property
    def visual(self):
        return self.model.visual

    @property
    def num_tasks(self):
        return int(self.task_sizes.shape[0])

    @property
    def num_seen_classes(self):
        return int(self.task_sizes.sum().item())

    def _task_class_ids(self, task_id):
        start = int(self.task_sizes[:task_id].sum())
        return list(range(start, start + int(self.task_sizes[task_id])))

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    def update_task(self, num_new_classes):
        num_new_classes = int(num_new_classes)
        if num_new_classes <= 0:
            raise ValueError("update_task requires num_new_classes > 0.")
        self._cur_task += 1
        self._text_token_cache.clear()
        self.task_sizes = torch.cat(
            [self.task_sizes, torch.tensor([num_new_classes], device=self.task_sizes.device)]
        )
        self.visual_means = torch.cat(
            [
                self.visual_means,
                torch.zeros(
                    num_new_classes,
                    len(self.layers),
                    self.num_tokens,
                    self.d_vision,
                    device=self.visual_means.device,
                ),
            ]
        )
        self.t2v_class_responses = torch.cat([
            self.t2v_class_responses, self.t2v_class_responses.new_zeros(num_new_classes, self.d_text)
        ])
        self.cached_text_prototypes = torch.cat(
            [
                self.cached_text_prototypes,
                torch.zeros(
                    num_new_classes, self.d_text, device=self.cached_text_prototypes.device
                ),
            ]
        )
        self.t2v.add_task()

    def stage_visual_evidence(self, loader, class_ids, device):
        class_ids = [int(c) for c in class_ids]
        means = self.evidence.class_means(loader, class_ids, device)
        start = self.num_seen_classes - len(class_ids)
        self.visual_means[start:self.num_seen_classes] = means.to(self.visual_means.device)

    def _tokens_of(self, rows):
        return self.visual_means[rows].reshape(-1, self.d_vision).T

    def protected_params(self):
        return [(self.v2t.B, self.gp_B), (self.t2v.modulation.C, self.gp_C)]

    @torch.no_grad()
    def finalize_gp(self):
        task = self._cur_task
        n_hist = self.num_seen_classes - int(self.task_sizes[task])
        self.gp_B.update(self._tokens_of(slice(n_hist, self.num_seen_classes)))
        self.gp_B.rebuild()
        self.gp_C.update(self.task_response(task).unsqueeze(1))
        self.gp_C.rebuild()

    def encode_classes(self, class_names, templates, start=0, end=None, *, with_response=False, cache_tokens=True):
        names = tuple(class_names)
        templates = (templates,) if isinstance(templates, str) else tuple(templates)
        end = len(names) if end is None else end
        if start == end:
            empty = self.visual_means.new_empty((0, self.d_text))
            return (empty, empty) if with_response else empty

        key = (names, templates)
        tokens = self._text_token_cache.get(key) if cache_tokens else None
        if tokens is None:
            texts = [template.format(name) for name in names for template in templates]
            tokens = self.tokenizer(texts).reshape(len(names), len(templates), -1)
        tokens = tokens.to(self.visual_means.device)
        if cache_tokens:
            self._text_token_cache[key] = tokens

        rows = tokens[start:end].flatten(0, 1)
        projected = self.v2t(self.visual_means[start:end])
        encoded, responses = [], []
        for offset in range(0, rows.shape[0], self.text_forward_rows):
            chunk = rows[offset:offset + self.text_forward_rows]
            indices = torch.arange(offset, offset + len(chunk), device=rows.device) // len(templates)
            prompts = projected[indices].transpose(0, 1)
            output = self.text.encode_rows(chunk, prompts, with_response=with_response)
            if with_response:
                output, response = output
                responses.append(response)
            encoded.append(output)

        shape = (end - start, len(templates), self.d_text)
        prototypes = F.normalize(torch.cat(encoded).reshape(shape).mean(dim=1), dim=-1)
        if not with_response:
            return prototypes
        task_inputs = torch.cat(responses).reshape(shape).mean(dim=1)
        return prototypes, task_inputs

    def training_text(self, class_names, template, known_classes):
        known = int(known_classes)
        if self.cached_text_prototypes.shape[0] < known:
            raise RuntimeError(
                f"Prototype cache has {self.cached_text_prototypes.shape[0]} rows, expected {known}."
            )
        current, responses = self.encode_classes(class_names, template, start=known, with_response=True)
        if known > 0:
            text_features = torch.cat(
                [self.cached_text_prototypes[:known].detach().to(current.dtype), current], dim=0
            )
        else:
            text_features = current
        live = self.t2v.modulate(responses.mean(dim=0))
        return text_features, live

    @torch.no_grad()
    def refresh_training_text(self, class_names, template):
        n = self.num_seen_classes
        _, responses = self.encode_classes(class_names, template, end=n, with_response=True)
        self.t2v_class_responses[:n].copy_(responses)

    @torch.no_grad()
    def evaluation_context(self, class_names, templates):
        features, responses = self.encode_classes(
            class_names, templates, end=self.num_seen_classes, with_response=True, cache_tokens=False
        )
        modulations = []
        for task_id in range(self.num_tasks):
            response = self.task_response(task_id, responses=responses)
            gamma, beta = self.t2v.modulate(response)
            modulations.append((gamma, beta))
        return features, tuple(modulations)

    @torch.no_grad()
    def refresh_old_text(self, class_names, template, known_classes):
        n = min(int(known_classes), self.num_seen_classes)
        self.cached_text_prototypes[:n].copy_(self.encode_classes(class_names, template, end=n))

    @torch.no_grad()
    def refresh_task_modulations(self):
        for task_id in range(self.num_tasks):
            response = self.task_response(task_id)
            gamma, beta = self.t2v.modulate(response)
            self.t2v.set_cache(task_id, gamma, beta)

    def task_response(self, task_id, *, responses=None):
        values = self.t2v_class_responses if responses is None else responses
        return values[self._task_class_ids(task_id)].mean(dim=0)

    def _modulations(self, live=None):
        modulations = []
        for task_id in range(self.num_tasks):
            if task_id == self._cur_task and live is not None:
                modulations.append(live)
            elif self.t2v.is_ready(task_id):
                modulations.append(self.t2v.cached(task_id))
            else:
                modulations.append(self.t2v.modulate(self.task_response(task_id)))
        return modulations

    @torch.no_grad()
    def freeze_auxiliary_snapshot(self):
        if bool(self.auxiliary_snapshot_ready):
            raise RuntimeError("The auxiliary modulation snapshot is already frozen.")
        gamma, beta = self.t2v.cached(0)
        self.auxiliary_gamma.copy_(gamma)
        self.auxiliary_beta.copy_(beta)
        self.auxiliary_snapshot_ready.fill_(True)

    def encode_raw_image(self, x):
        return self.model.encode_image(x)

    def encode_feature(self, z, live=None, *, modulations=None):
        selected = self._modulations(live) if modulations is None else modulations
        return self.t2v.adapted(z, selected)

    def encode_image(self, x, live=None, *, modulations=None):
        return self.encode_feature(self.encode_raw_image(x), live, modulations=modulations)

    @torch.no_grad()
    def encode_vit_feature(self, x):
        visual = self.visual
        x = self.evidence._stem(x)
        x = visual.transformer(x)
        x = visual.ln_post(x)
        pooled, _ = visual._global_pool(x)
        return pooled.float()

    def encode_task0_adapted(self, z):
        if not bool(self.auxiliary_snapshot_ready):
            return z
        return z + self.t2v.adapters[0](z, self.auxiliary_gamma, self.auxiliary_beta)

    @torch.no_grad()
    def auxiliary_features(self, x, raw_clip=None):
        if raw_clip is None:
            raw_clip = self.encode_raw_image(x)
        raw768 = F.normalize(self.encode_vit_feature(x), dim=-1)
        adapt512 = F.normalize(self.encode_task0_adapted(raw_clip), dim=-1)
        feats = torch.cat([raw768, adapt512], dim=-1)
        return self.auxiliary_projector(feats)

    def _split_train_val(self, features, labels, val_ratio):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + max(self._cur_task, 0))
        train_feats, train_lbls, val_feats, val_lbls = [], [], [], []
        for cls in labels.unique().tolist():
            cls = int(cls)
            idx = (labels == cls).nonzero(as_tuple=True)[0]
            n = idx.numel()
            if n == 0:
                continue
            if n == 1:
                train_feats.append(features[idx])
                train_lbls.append(labels[idx])
                continue
            perm = idx[torch.randperm(n, generator=gen)]
            n_val = max(1, int(round(n * val_ratio)))
            n_val = min(n_val, n - 1)
            val_feats.append(features[perm[:n_val]])
            val_lbls.append(labels[perm[:n_val]])
            train_feats.append(features[perm[n_val:]])
            train_lbls.append(labels[perm[n_val:]])
        train_features = torch.cat(train_feats) if train_feats else features
        train_labels = torch.cat(train_lbls) if train_lbls else labels
        if not val_feats:
            return train_features, train_labels, None, None
        return train_features, train_labels, torch.cat(val_feats), torch.cat(val_lbls)

    @torch.no_grad()
    def collect_auxiliary_features(self, loader, device):
        vecs, labels = [], []
        for _, inputs, targets in loader:
            inputs = inputs.to(device)
            vecs.append(self.auxiliary_features(inputs))
            labels.append(targets.to(device))
        if not vecs:
            return (
                torch.empty(0, self.auxiliary_feat_dim, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        return torch.cat(vecs, dim=0), torch.cat(labels, dim=0)

    @torch.no_grad()
    def update_auxiliary(self, known_classes, total_classes, loader, device):
        features, labels = self.collect_auxiliary_features(loader, device)
        if features.numel() == 0:
            return
        if int(known_classes) == 0:
            train_feat, train_lbl, val_feat, val_lbl = self._split_train_val(
                features, labels, val_ratio=self.val_ratio
            )
            self.selected_auxiliary_lambda = self.auxiliary.select_lambda(
                train_feat, train_lbl, val_feat, val_lbl, total_classes, self.auxiliary_lambdas
            )
            logging.info("Selected auxiliary lambda: %.8g", self.selected_auxiliary_lambda)
        self.auxiliary.update(features, labels, total_classes, self.selected_auxiliary_lambda)

    @torch.no_grad()
    def set_replay_stats(self, class_ids, means, covs):
        class_ids = [int(c) for c in class_ids]
        expected = self.replay_means.shape[0]
        if class_ids != list(range(expected, expected + len(class_ids))):
            raise ValueError("Replay statistics must be appended in class order.")
        self.replay_means = torch.cat([self.replay_means, means.to(self.replay_means)])
        self.replay_covs = torch.cat([self.replay_covs, covs.to(self.replay_covs)])

    def auxiliary_class_scores(self, inputs, raw_clip=None):
        features = self.auxiliary_features(inputs, raw_clip=raw_clip)
        scores = self.auxiliary(features)
        return scores / scores.norm(dim=-1, keepdim=True).clamp_min(1e-7)

    @torch.no_grad()
    def forward(self, images, evaluation):
        text, modulations = evaluation
        raw = self.encode_raw_image(images)
        adapted = F.normalize(self.encode_feature(raw, modulations=modulations), dim=-1)
        clip_scores = adapted @ text.T
        auxiliary_scores = self.auxiliary_class_scores(images, raw_clip=raw)
        if clip_scores.shape != auxiliary_scores.shape:
            raise RuntimeError("CLIP and auxiliary scores address different classes")
        return self.aux * auxiliary_scores + (1.0 - self.aux) * clip_scores

    def current_params(self):
        return self.t2v.current_params() + [self.v2t.B]
