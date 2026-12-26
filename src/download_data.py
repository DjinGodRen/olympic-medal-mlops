"""Download the Olympic athletes and results dataset with Kaggle CLI."""

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/raw")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "kaggle", "datasets", "download",
        "-d", "heesoo37/120-years-of-olympic-history-athletes-and-results",
        "-p", str(output),
        "--unzip",
    ], check=True)
    print(f"Downloaded Olympic data to {output}")


if __name__ == "__main__":
    main()
