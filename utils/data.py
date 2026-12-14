from pathlib import Path

import numpy as np
from torchvision import datasets, transforms


def build_transform():
    return transforms.Compose([
        transforms.Resize((224, 224), transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ])


def load_splits(dataset_name, data_root):
    root = Path(data_root)
    if dataset_name == "cifar224":
        train = datasets.cifar.CIFAR100(str(root), train=True, download=True)
        test = datasets.cifar.CIFAR100(str(root), train=False, download=False)
        return (train.data, np.array(train.targets)), (test.data, np.array(test.targets))

    folders = {"imagenetr": "imagenet-r", "ucf101": "ucf"}
    directory = root / folders.get(dataset_name, dataset_name)
    aliases = {"cub": "cub200_imagefolder", "ucf101": "ucf101"}
    if dataset_name in aliases and not (directory / "train").is_dir():
        directory = root / aliases[dataset_name]
    test_split = "test"
    if dataset_name in aliases and not (directory / "test").is_dir():
        test_split = "val"
    train = datasets.ImageFolder(str(directory / "train"))
    test = datasets.ImageFolder(str(directory / test_split))
    if train.class_to_idx != test.class_to_idx:
        raise ValueError(f"Class folders must match between train and {test_split} in {directory}.")
    return _image_folder(train), _image_folder(test)


def _image_folder(dataset):
    images, labels = zip(*dataset.imgs)
    return np.array(images), np.array(labels)
