import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    for config in sorted((root / "exps" / "bida").glob("*.json")):
        print(f"Running {config.name}", flush=True)
        subprocess.run([sys.executable, "main.py", "--config", str(config)], cwd=root, check=True)


if __name__ == "__main__":
    main()
