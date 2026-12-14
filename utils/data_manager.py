import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from utils.data import build_transform, load_splits


def _read_metadata(filename, dataset_name):
    with Path(__file__).with_name(filename).open(encoding="utf-8") as handle:
        return json.load(handle)[dataset_name]


class DataManager:
    def __init__(self, dataset_name, shuffle, seed, init_cls, increment, args=None):
        root = os.environ.get("BIDA_DATA_ROOT") or (args or {}).get("data_root", "./data")
        self.dataset_name = dataset_name
        self.use_path = dataset_name != "cifar224"
        labels = _read_metadata("labels.json", dataset_name)
        self._data_to_prompt = _read_metadata("templates.json", dataset_name)
        train, test = load_splits(dataset_name, root)
        self._train_data, train_targets = train
        self._test_data, test_targets = test
        self._transforms = {"train": build_transform(), "test": build_transform()}

        num_classes = len(np.unique(train_targets))
        if num_classes != len(labels):
            raise ValueError(
                f"{dataset_name} has {num_classes} training classes, but utils/labels.json "
                f"lists {len(labels)}. Use the corresponding benchmark subset."
            )
        if shuffle:
            np.random.seed(seed)
            self._class_order = np.random.permutation(num_classes).tolist()
        else:
            self._class_order = list(range(num_classes))
        self._class_to_label = [labels[index] for index in self._class_order]
        class_indices = np.argsort(self._class_order)
        self._train_targets = class_indices[train_targets]
        self._test_targets = class_indices[test_targets]

        self._increments = [init_cls]
        for start in range(init_cls, num_classes, increment):
            self._increments.append(min(increment, num_classes - start))

    @property
    def nb_tasks(self):
        return len(self._increments)

    def get_task_size(self, task):
        return self._increments[task]

    def get_dataset(self, indices, source, mode):
        if source == "train":
            images, targets = self._train_data, self._train_targets
        elif source == "test":
            images, targets = self._test_data, self._test_targets
        else:
            raise ValueError(f"Unknown data source {source!r}")
        selected = np.concatenate([np.where(targets == index)[0] for index in indices])
        return IncrementalDataset(
            images[selected], targets[selected], self._transforms[mode], self.use_path
        )


class IncrementalDataset(Dataset):
    def __init__(self, images, labels, transform, use_path):
        self.images = images
        self.labels = labels
        self.transform = transform
        self.use_path = use_path

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if self.use_path:
            with Image.open(self.images[index]) as source:
                image = source.convert("RGB")
        else:
            image = Image.fromarray(self.images[index])
        return index, self.transform(image), self.labels[index]
