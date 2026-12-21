"""Replot saved deficit/TI slices using their original processing and colour options."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_wake_deficit_yz import CASES, render_slices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Saved slice NPZ with adjacent JSON")
    parser.add_argument("--output-folder", type=Path, required=True)
    cli = parser.parse_args()
    if cli.input.parent.resolve() == cli.output_folder.resolve():
        parser.error("Choose a different output folder to preserve source artifacts")
    manifest = json.loads(cli.input.with_suffix(".json").read_text(encoding="utf-8"))
    options = dict(quantity="wake-deficit", binned=False, static_bin_step=0.1,
                   difference_bin_step=0.025, difference_limit=None, st_lf=0.6, st_hf=1.5)
    options.update(manifest["arguments"])
    options.update(output_folder=cli.output_folder, saved_slices=str(cli.input.resolve()))
    args = argparse.Namespace(**options)
    with np.load(cli.input) as archive:
        arrays = {key: archive[key] for key in archive.files}
    panels = {}
    for record in manifest["planes"]:
        case, col = record["case"], record["column"]
        key = f"{case}_{record['volume_distance']:g}D"
        if args.slices_per_volume > 1:
            key += f"_slice{col % args.slices_per_volume + 1}"
        panels[CASES.index(case), col] = (
            arrays[key + "_z"], arrays[key + "_y"], arrays[key + "_plotted"], record["x"])
    render_slices(args, panels, manifest["planes"], arrays)


if __name__ == "__main__":
    main()
