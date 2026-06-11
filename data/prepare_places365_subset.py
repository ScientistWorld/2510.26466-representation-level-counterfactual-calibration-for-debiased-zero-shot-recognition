"""Prepare a small Places365 validation subset for external RCC contexts.

The paper's external-context variant uses Places365 scene images as a pool of
candidate background embeddings.  The full training set is unnecessary for the
Waterbirds reproduction, so this script extracts a deterministic validation
subset for the scene categories listed in the official RCC README.
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path


WATERBIRDS_SCENES = [
    "marsh",
    "pond",
    "lake-natural",
    "river",
    "swamp",
    "creek",
    "canal-natural",
    "fishpond",
    "forest-broadleaf",
    "bamboo_forest",
    "orchard",
    "field-cultivated",
    "field-wild",
    "pasture",
    "farm",
    "forest_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--places-root", default="data/downloads/places365")
    parser.add_argument("--output-root", default="data/downloads/places365_waterbirds_subset")
    parser.add_argument("--samples-per-scene", type=int, default=50)
    return parser.parse_args()


def canonical_scene_name(category_path: str) -> str:
    parts = category_path.strip().split("/")
    scene_parts = [part for part in parts if part][1:]
    return "-".join(scene_parts)


def load_label_to_scene(categories_path: Path) -> dict[int, str]:
    label_to_scene: dict[int, str] = {}
    for line in categories_path.read_text().splitlines():
        if not line.strip():
            continue
        category_path, label = line.split()
        label_to_scene[int(label)] = canonical_scene_name(category_path)
    return label_to_scene


def load_selected_files(
    filelist_tar: Path,
    label_to_scene: dict[int, str],
    samples_per_scene: int,
) -> dict[str, list[str]]:
    selected = set(WATERBIRDS_SCENES)
    by_scene: dict[str, list[str]] = defaultdict(list)
    with tarfile.open(filelist_tar) as tar:
        val_file = tar.extractfile("places365_val.txt")
        if val_file is None:
            raise FileNotFoundError("places365_val.txt was not found in the filelist tar.")
        for raw_line in val_file:
            filename, raw_label = raw_line.decode("utf-8").split()
            scene = label_to_scene[int(raw_label)]
            if scene in selected and len(by_scene[scene]) < samples_per_scene:
                by_scene[scene].append(f"val_256/{filename}")
    missing = sorted(selected - set(by_scene))
    if missing:
        raise RuntimeError(f"Missing selected Places365 scenes in validation list: {missing}")
    return dict(by_scene)


def extract_subset(val_tar: Path, output_root: Path, selected_files: dict[str, list[str]]) -> None:
    expected_count = sum(len(files) for files in selected_files.values())
    done_marker = output_root / f".prepared_{expected_count}.txt"
    if done_marker.exists():
        return

    output_root.mkdir(parents=True, exist_ok=True)
    wanted = {member_name: scene for scene, files in selected_files.items() for member_name in files}
    with tarfile.open(val_tar) as tar:
        members = {member.name: member for member in tar if member.name in wanted}
        missing = sorted(set(wanted) - set(members))
        if missing:
            raise RuntimeError(f"Missing selected images in Places365 val tar: {missing[:5]}")
        for member_name, scene in sorted(wanted.items()):
            target_dir = output_root / scene
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / Path(member_name).name
            if target_path.exists():
                continue
            source = tar.extractfile(members[member_name])
            if source is None:
                raise RuntimeError(f"Could not extract {member_name}")
            with source, target_path.open("wb") as out:
                shutil.copyfileobj(source, out)

    done_marker.write_text(
        f"Prepared {expected_count} Places365 validation images for Waterbirds external contexts.\n"
    )


def main() -> None:
    args = parse_args()
    places_root = Path(args.places_root)
    output_root = Path(args.output_root)
    label_to_scene = load_label_to_scene(places_root / "categories_places365.txt")
    selected_files = load_selected_files(
        places_root / "filelist_places365-standard.tar",
        label_to_scene,
        args.samples_per_scene,
    )
    extract_subset(places_root / "val_256.tar", output_root, selected_files)
    for scene in WATERBIRDS_SCENES:
        print(f"{scene}: {len(selected_files[scene])}")


if __name__ == "__main__":
    main()
