"""Add mean instantaneous speed to existing mean products using their raw sources."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptv_flow.postprocess import add_mean_instantaneous_speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="mean.nc or folder containing mean files")
    parser.add_argument("--chunk-size", type=int, default=50)
    args = parser.parse_args()
    paths = [args.input] if args.input.is_file() else sorted(args.input.rglob("mean.nc"))
    if not paths:
        raise SystemExit("No mean files found")
    for path in paths:
        add_mean_instantaneous_speed(path, args.chunk_size)


if __name__ == "__main__":
    main()
