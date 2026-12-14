import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch

from utils import factory
from utils.data_manager import DataManager


def set_training_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def _grouped_accuracy(correct, labels, known_classes, total_classes):
    def percentage(mask):
        values = correct[mask]
        return round(float(values.mean() * 100), 2) if values.size else 0

    scores = {"total": round(float(correct.mean() * 100), 2)}
    for start in range(0, total_classes, 10):
        end = min(start + 10, total_classes)
        scores[f"{start:02d}-{end - 1:02d}"] = percentage((labels >= start) & (labels < end))
    old = percentage(labels < known_classes)
    new = percentage(labels >= known_classes)
    harmonic = 2 * old * new / (old + new) if old + new else 0.0
    scores.update(old=old, new=new, harmonic=round(harmonic, 2))
    return scores


def train(cfg):
    initial = 0 if cfg["init_cls"] == cfg["increment"] else cfg["init_cls"]
    protocol = f"B{initial}_Inc{cfg['increment']}"
    output = Path("logs") / "bida" / cfg["dataset"] / protocol
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output / "training.log")],
    )

    if not torch.cuda.is_available():
        raise RuntimeError("BiDA requires a CUDA-enabled PyTorch installation and an NVIDIA GPU.")
    torch.cuda.set_device(cfg["device"])
    logging.info("weight_decay: %s", cfg["weight_decay"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    data = DataManager(
        cfg["dataset"], cfg["shuffle"], cfg["seed"], cfg["init_cls"], cfg["increment"], cfg
    )
    if len(data._class_order) != cfg["total_class_num"]:
        raise ValueError(f"Expected {cfg['total_class_num']} classes, found {len(data._class_order)}.")
    logging.info("Class order: %s", data._class_order)
    set_training_seed(cfg["training_seed"])
    learner = factory.get_model(cfg["model_name"], cfg)
    curve, top5_curve = [], []
    for _ in range(data.nb_tasks):
        learner.incremental_train(data)
        predictions, labels = learner.eval_task()
        correct = predictions[:, 0] == labels
        curve.append(float(correct.mean() * 100))
        top5 = (predictions[:, :5] == labels[:, None]).any(axis=1)
        top5_curve.append(round(float(top5.mean() * 100), 2))
        scores = _grouped_accuracy(correct, labels, learner._known_classes, learner._total_classes)
        logging.info("CNN: %s", scores)
        logging.info("CNN top1 curve: %s", [round(value, 2) for value in curve])
        logging.info("CNN top5 curve: %s", top5_curve)
        logging.info("Average Accuracy (CNN): %s", float(np.mean(curve)))
        learner.after_task()

    results = {
        "dataset": cfg["dataset"],
        "protocol": protocol,
        "top1": curve,
        "average_incremental_accuracy": float(np.mean(curve)),
        "final_accuracy": curve[-1],
    }
    logging.info("Average incremental accuracy: %.2f", results["average_incremental_accuracy"])
    logging.info("Final accuracy: %.2f", results["final_accuracy"])
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
