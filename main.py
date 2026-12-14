import argparse
import json
import os
from pathlib import Path


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if cfg["optimizer"] != "adam":
        raise ValueError("The BiDA benchmark uses Adam.")
    if int(cfg["num_visual_tokens"]) < 1:
        raise ValueError("num_visual_tokens must be >= 1")
    if not 0.0 < cfg["gp_epsilon"] < 1.0:
        raise ValueError("gp_epsilon must lie in (0, 1)")
    if not 0.0 <= cfg["aux"] <= 1.0:
        raise ValueError("aux must lie in [0, 1]")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Run a BiDA class-incremental experiment.")
    parser.add_argument("--config", type=Path, default=Path("exps/bida/aircraft_0_10.json"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    if os.environ.get("BIDA_CLIP_PATH"):
        cfg["backbone_pretrained"] = os.environ["BIDA_CLIP_PATH"]

    from trainer import train

    train(cfg)


if __name__ == "__main__":
    main()
