import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    input_root = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    patterns = ["curves.png", "confusion_matrix.png", "tsne_source_target.png", "tsne_clip_features.png", "qualitative_samples.png", "pseudo_label_stats.png"]
    for pattern in patterns:
        for path in input_root.rglob(pattern):
            relative = path.relative_to(input_root)
            destination = output_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)


if __name__ == "__main__":
    main()
