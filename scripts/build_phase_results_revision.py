"""Regenerate Figures 7--9 in a separate PPTX, without producing PDFs."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
RAW = Path(r"E:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10")


def command_text(args, multiline=False):
    separator = " " + chr(96) + "\n  " if multiline else " "
    return "python " + separator.join("'" + str(a).replace("'", "''") + "'" for a in args)


def text(slide, value, x, y, width, height, size=16, bold=False, mono=False):
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height)).text_frame
    frame.word_wrap = True
    for index, line in enumerate(value.splitlines()):
        p = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        p.text = line
        p.font.name = "Consolas" if mono else "Aptos"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string("18364B")


def picture(slide, path):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(15.3 / iw, 7.55 / ih)
    w, h = iw * scale, ih * scale
    slide.shapes.add_picture(str(path), Inches(.35+(15.3-w)/2),
                            Inches(.85+(7.55-h)/2), width=Inches(w), height=Inches(h))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW)
    parser.add_argument("--pulsing-folder", type=Path,
                        default=REPO / "outputs/wake_pulsing_radial_annular_available")
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    out = (args.output_directory or REPO / "outputs" /
           ("phase_results_revision_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    raw, pulsing = args.raw_root.resolve(), args.pulsing_folder.resolve()
    f7, f8, f9 = out / "figure7", out / "figure8.png", out / "figure9"
    commands = [
        ["scripts/plot_wake_phase_maps.py", str(raw), "--radial",
         "--radial-bin-width", "25", "--min-radial-cells", "3", "--component", "u",
         "--exclude-1-625d", "--mean-limits", "0", "1", "--transverse-limits", "0", "0.6",
         "--min-valid-fraction", "0.5", "--title",
         r"Surge, $St=0.6$: phase-conditioned wake response",
         "--formats", "png", "--output-folder", str(f7)],
        ["scripts/plot_harmonic_recap.py", str(raw), "--components", "u", "v",
         "--radial-average", "--radial-bin-width", "25", "--min-r2", "0.9",
         "--radial-x-crop", "0.1", "--cmap", "cividis", "--vmin", "0", "--vmax", "0.85",
         "--colorbar-label", r"$A_i\ [\mathrm{m\,s^{-1}}]$", "--column-titles",
         "--output", str(f8)],
        ["scripts/plot_wake_pulsing_peak_to_peak.py", str(pulsing),
         "--formats", "png", "--output-folder", str(f9)],
    ]
    captions = [
        "Phase-conditioned streamwise wake response for surge at St = 0.6. "
        "The upper panel shows the radially averaged temporal mean velocity, ū/U∞; "
        "the remaining panels show the coherent fluctuation, ũ/U∞, at four imposed-motion phases. "
        "These are phase-conditioned fields, not instantaneous snapshots. Phase zero is the neutral "
        "hexapod position with the hub moving upstream. Positive fluctuations indicate a reduced "
        "local deficit. Averages use retained upper-wake measurements; blank regions are unmeasured or excluded.",
        "Radial averages of local first-harmonic amplitudes for streamwise (left) and vertical (right) "
        "velocity under surge and pitch at St = 0.6 and 1.5. Amplitudes are dimensional (m s⁻¹); "
        "U∞ = 4 m s⁻¹. Local harmonic fits to phase-bin means must satisfy R² > 0.9 before radial "
        "averaging. Each component is masked independently. These are averages of local amplitudes, "
        "not amplitudes of a spatially averaged waveform. Blank regions are unmeasured or excluded.",
        "Phase-resolved wake-deficit pulsing for surge and pitch at St = 0.6 and 1.5. "
        "Left: annular-area-weighted deficit δₘ(x, φ) at selected downstream positions. "
        "Right: peak-to-peak modulation Aₚₚ = maxφ δₘ − minφ δₘ, calculated after spatial averaging "
        "without a harmonic R² filter. The estimate uses the measured upper-wake region; contributing "
        "cells may vary with phase. Limited surge coverage in the final volume warrants caution "
        "when interpreting its apparent downstream increase.",
    ]
    paths = [f7 / "SurgeLF_u_mean-u_radial.png", f8, f9 / "wake_deficit_peak_to_peak.png"]
    names = ["Phase-conditioned wake response", "Local harmonic amplitudes",
             "Spatially averaged deficit modulation"]
    for index, command in enumerate(commands, 7):
        print(f"Generating Figure {index}", flush=True)
        subprocess.run([sys.executable, *command], cwd=REPO, check=True)
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(16), Inches(10)
    for index, (path, name, caption, command) in enumerate(zip(paths, names, captions, commands), 7):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        text(slide, f"Figure {index} | {name}", .4, .15, 15.2, .5, 25, True)
        picture(slide, path)
        text(slide, caption, .5, 8.5, 15, 1.3, 14)
        cmd = command_text(command)
        slide.notes_slide.notes_text_frame.text = (
            f"CAPTION\n{caption}\n\nREPRODUCTION\nRun from:\n{REPO}\n\n{cmd}\n\n"
            "PNG output only. Prior figures and slides are unchanged.\n"
            + ("R² > 0.9 replaces 0.85 in the supplied slide.\n" if index == 8 else ""))
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        text(slide, f"Figure {index} | Reproduction command", .5, .3, 15, .6, 26, True)
        text(slide, "Run in PowerShell from:", .5, 1.1, 15, .4, 18)
        text(slide, str(REPO), .5, 1.6, 15, .8, 14, mono=True)
        # Keep option/value pairs on one line for a compact copyable command.
        lines = [command_text(command[:2])]
        j = 2
        while j < len(command):
            group = [command[j]]
            j += 1
            while j < len(command) and not str(command[j]).startswith("--"):
                group.append(command[j])
                j += 1
            lines.append("  " + " ".join("'" + str(a).replace("'", "''") + "'" for a in group))
        pretty = (" " + chr(96) + "\n").join(lines)
        text(slide, pretty, .5, 2.6, 15, 5.8, 15, mono=True)
        text(slide, "Rebuild the complete PPTX in a new timestamped folder:", .5, 8.65, 15, .4, 17)
        text(slide, "python scripts/build_phase_results_revision.py", .5, 9.1, 15, .4, 17, mono=True)
        slide.notes_slide.notes_text_frame.text = cmd
    destination = out / "Phase_average_results_Figures_7-9_revised.pptx"
    deck.save(destination)
    (out / "commands.ps1").write_text(
        "# Run from the PTV_code repository. PNG output only.\n" +
        "\n\n".join(command_text(c) for c in commands) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "raw_root": str(raw), "pulsing_folder": str(pulsing),
        "commands": commands, "captions": captions, "deck": str(destination),
        "figures": list(map(str, paths)), "harmonic_r2_threshold": .9,
        "harmonic_amplitude_units": "m/s",
    }, indent=2), encoding="utf-8")
    assert not list(out.rglob("*.pdf"))
    assert len(Presentation(destination).slides) == 6
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
