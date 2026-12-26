"""Read data fingerprints from the committed DVC pointer files."""

from pathlib import Path

import yaml


def get_data_version(root: Path, config: dict) -> str:
    versions = []
    for key in ("raw_data", "noc_regions"):
        pointer_path = root / f"{config['paths'][key]}.dvc"
        with pointer_path.open(encoding="utf-8") as pointer_file:
            pointer = yaml.safe_load(pointer_file)
        versions.append(f"{key}:{pointer['outs'][0]['md5']}")
    return ";".join(versions)
