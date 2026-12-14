import logging

import numpy as np
import torch
from torch.utils.data import DataLoader


class BaseLearner:
    def __init__(self, cfg):
        self.cfg = cfg
        self._cur_task = -1
        self._known_classes = 0
        self._total_classes = 0
        self.topk = 5
        self._device = torch.device(cfg["device"])
        self.num_workers = int(cfg["num_workers"])
        self.batch_size = int(cfg["batch_size"])

    def _prepare_task(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))
        self.data_manager = data_manager
        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes), source="train", mode="train"
        )
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test", mode="test"
        )
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers
        )
        evaluation_seed = int(self.cfg.get("training_seed", 1)) + self._cur_task
        test_generator = torch.Generator().manual_seed(evaluation_seed)
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
            generator=test_generator,
        )
