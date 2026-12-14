import logging

import numpy as np
import torch
from torch import optim
from torch.distributions import MultivariateNormal
from torch.utils.data import DataLoader
import torch.nn.functional as F

from convs.projections import step_with_protection
from models.base import BaseLearner
from utils.inc_net import BidaNet
from utils.loss import compute_clip_loss


REPLAY_COV_EPSILON = 1e-5


class Learner(BaseLearner):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._network = BidaNet(cfg)
        self.epochs = int(cfg["epochs"])
        self.min_lr = float(cfg["min_lr"])
        self.weight_decay = float(cfg["weight_decay"])
        self.use_training_amp = cfg["use_training_amp"] and torch.cuda.is_bf16_supported()
        self._replay_distributions = {}
        self.num_replay_samples_per_class = int(cfg["num_replay_samples_per_class"])
        self.old_text_cache_refresh_epochs = max(1, int(cfg["old_text_cache_refresh_epochs"]))

    @staticmethod
    def _train_template(templates):
        return templates[0] if isinstance(templates, (list, tuple)) else templates

    def incremental_train(self, data_manager):
        self._prepare_task(data_manager)
        self._network.to(self._device)
        self._network.update_task(num_new_classes=self._total_classes - self._known_classes)
        self._collect_visual_evidence()
        if self._known_classes > 0:
            self._update_auxiliary()
        class_to_label = self.data_manager._class_to_label
        templates = self.data_manager._data_to_prompt
        self._train(class_to_label, templates)
        self._network.eval()
        self._finalize_training_stage(class_to_label, self._train_template(templates))

    def _current_class_loader(self):
        dataset = self.data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes), source="train", mode="test"
        )
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

    def _collect_visual_evidence(self):
        class_ids = range(self._known_classes, self._total_classes)
        self._network.stage_visual_evidence(self._current_class_loader(), class_ids, self._device)

    def _update_auxiliary(self):
        self._network.update_auxiliary(
            self._known_classes, self._total_classes, self._current_class_loader(), self._device
        )

    def _finalize_training_stage(self, class_names, template):
        net = self._network
        net.refresh_training_text(class_names[: self._total_classes], template)
        net.refresh_task_modulations()
        if self._known_classes == 0:
            net.freeze_auxiliary_snapshot()
            self._update_auxiliary()
        net.finalize_gp()

    def after_task(self):
        self._network.eval()
        self._collect_gaussian_replay_stats()
        self._known_classes = self._total_classes

    def _build_optimizer(self):
        return optim.Adam(
            self._network.current_params(), lr=float(self.cfg["lr"]), weight_decay=self.weight_decay
        )

    def _train(self, class_to_label, templates):
        net = self._network
        total_labels = class_to_label[: self._total_classes]
        train_template = self._train_template(templates)
        use_text_cache = self._known_classes > 0
        optimizer = self._build_optimizer()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=self.min_lr
        )
        protected = net.protected_params()
        logit_scale = net.model.logit_scale.exp().detach()
        for epoch_idx in range(self.epochs):
            if use_text_cache and epoch_idx % self.old_text_cache_refresh_epochs == 0:
                net.refresh_old_text(total_labels, train_template, self._known_classes)
            net.train()
            losses = torch.zeros((), device=self._device, dtype=torch.float32)
            for batch_idx, (_, inputs, targets) in enumerate(self.train_loader, start=1):
                inputs = inputs.to(self._device)
                targets = targets.to(self._device)
                with torch.autocast("cuda", enabled=self.use_training_amp, dtype=torch.bfloat16):
                    text_features, live = net.training_text(total_labels, train_template, self._known_classes)
                    image_features = F.normalize(net.encode_image(inputs, live), dim=-1)
                    replay_features, replay_targets = self._forward_replay_features(live)
                    if replay_features is not None:
                        all_image_features = torch.cat([image_features, replay_features], dim=0)
                        all_targets = torch.cat([targets, replay_targets], dim=0)
                    else:
                        all_image_features, all_targets = image_features, targets
                    clip_loss = compute_clip_loss(
                        all_image_features, text_features, all_targets, logit_scale
                    )
                if not torch.isfinite(clip_loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch_idx + 1}, batch {batch_idx}")
                optimizer.zero_grad()
                clip_loss.backward()
                step_with_protection(optimizer, protected)
                losses += clip_loss.detach()
            scheduler.step()
            loss = float(losses) / len(self.train_loader)
            logging.info("Task %d, Epoch %d/%d, Loss %.4f", self._cur_task, epoch_idx + 1, self.epochs, loss)
        self._replay_distributions.clear()

    def _forward_replay_features(self, live=None):
        net = self._network
        if self._known_classes == 0:
            return None, None
        proto_x, proto_y = self._sample_replay(range(self._known_classes))
        return F.normalize(net.encode_feature(proto_x, live), dim=-1), proto_y

    def _sample_replay(self, selected_classes):
        proto_x, proto_y = [], []
        samples_per_class = max(1, int(self.num_replay_samples_per_class))
        for class_id in selected_classes:
            dist = self._replay_distributions.get(class_id)
            if dist is None:
                mean = self._network.replay_means[class_id].to(self._device)
                cov = self._network.replay_covs[class_id].to(self._device)
                dist = MultivariateNormal(mean, covariance_matrix=cov)
                self._replay_distributions[class_id] = dist
            samples = dist.sample((samples_per_class,))
            proto_x.append(samples)
            proto_y.append(
                torch.full((samples_per_class,), class_id, dtype=torch.long, device=self._device)
            )
        return torch.cat(proto_x, dim=0), torch.cat(proto_y, dim=0)

    def _collect_gaussian_replay_stats(self):
        loader = self._current_class_loader()
        all_features, all_targets = [], []
        with torch.no_grad():
            for _, inputs, targets in loader:
                inputs = inputs.to(self._device)
                all_features.append(self._network.encode_raw_image(inputs))
                all_targets.append(targets.to(self._device))
        all_features = torch.cat(all_features, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        dim = all_features.shape[1]
        eye = torch.eye(dim, device=self._device, dtype=all_features.dtype)
        means, covs = [], []
        for class_id in range(self._known_classes, self._total_classes):
            class_features = all_features[all_targets == class_id]
            if class_features.shape[0] == 0:
                raise RuntimeError(f"No training images for class {class_id}.")
            mean = class_features.mean(dim=0)
            centered = class_features - mean
            if class_features.shape[0] > 1:
                cov = torch.cov(centered.T)
            else:
                cov = torch.zeros(dim, dim, device=self._device, dtype=all_features.dtype)
            means.append(mean)
            covs.append(cov + REPLAY_COV_EPSILON * eye)
        self._network.set_replay_stats(
            range(self._known_classes, self._total_classes), torch.stack(means), torch.stack(covs)
        )

    @torch.no_grad()
    def eval_task(self):
        self._network.eval()
        names = self.data_manager._class_to_label[: self._total_classes]
        evaluation = self._network.evaluation_context(names, self.data_manager._data_to_prompt)
        predictions, labels = [], []
        for batch, (_, images, targets) in enumerate(self.test_loader, start=1):
            scores = self._network(images.to(self._device), evaluation)
            if not torch.isfinite(scores).all():
                raise FloatingPointError(f"Non-finite predictions at batch {batch}")
            predictions.append(torch.topk(scores, k=self.topk, dim=1, sorted=True)[1].cpu().numpy())
            labels.append(targets.numpy())
        return np.concatenate(predictions), np.concatenate(labels)
