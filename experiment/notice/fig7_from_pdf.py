"""Read Figure 8's points off the co-author's PDF panels.

The manuscript's behaviour panels (behavior_agents.pdf, behavior_return.pdf,
drawn 2026-10-06 by a co-author) were made from data this repository does
not hold. Their PDFs are matplotlib vector output, so every marker, label
and gridline sits in the page at an exact position: this reads them back --
the page and axes boxes, each axis's ticks, and per kitchen the circle (no
notice), the diamond (one-sided notice) and where its name is set -- and
turns the markers into data through the gridlines.

    python experiment/notice/fig7_from_pdf.py ~/Downloads/behavior_agents.pdf ~/Downloads/behavior_return.pdf

Writes outputs/notice/fig7_from_pdf.json, which
experiment/notice/plot_behavior_notice.py draws the manuscript panels from.
These are values read from a figure, not from the experiment's records.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/notice/fig7_from_pdf.json"
COLORS = {
    "split_0": "#0072B2", "split_1": "#D55E00", "outage_0": "#009E73",
    "outage_1": "#CC79A7", "distance_0": "#6F51A1", "distance_1": "#9B7500",
}
NUM = r"-?\d+(?:\.\d+)?"


def colour_of(r, g, b):
    rgb = "#{:02X}{:02X}{:02X}".format(*(round(float(v) * 255) for v in (r, g, b)))
    return next((n for n, c in COLORS.items() if c == rgb), rgb)


def read(path):
    page = PdfReader(path).pages[0]
    contents = page.get_contents()
    assert contents is not None, path
    # Text is two bytes a glyph (Identity-H) with the high byte zero here.
    text = contents.get_data().decode("latin1").replace("\x00", "").replace("\r", "\n")
    flat = " ".join(text.split())
    width, height = (float(v) for v in page.mediabox[2:])
    # The axes box: the clip every artist inside the axes is drawn under.
    clip = re.search(rf"q ({NUM}) ({NUM}) ({NUM}) ({NUM}) re W n", flat)
    assert clip is not None, path
    ax = [float(v) for v in clip.groups()]

    # Ticks: each tick mark (a 3.5 pt stroke off the spine) is followed by
    # its label, so pair them in order.
    ticks = {"x": [], "y": []}
    for m in re.finditer(rf"({NUM}) ({NUM}) m ({NUM}) ({NUM}) l B .*?\[ ((?:\([^)]*\) ?)+)\] TJ", flat):
        x0, y0, x1, y1 = (float(v) for v in m.groups()[:4])
        label = "".join(re.findall(r"\(([^)]*)\)", m.group(5)))
        try:
            value = float(label)
        except ValueError:
            continue
        if abs(x0 - x1) < 1e-6 and abs(abs(y0 - y1) - 3.5) < 1e-3:
            ticks["x"].append((x0, value))
        elif abs(y0 - y1) < 1e-6 and abs(abs(x0 - x1) - 3.5) < 1e-3:
            ticks["y"].append((y0, value))

    def mapping(pairs):
        pos, val = np.array(pairs).T
        slope, intercept = np.polyfit(pos, val, 1)
        return lambda p: float(slope * p + intercept), float(np.max(np.abs(slope * pos + intercept - val)))

    to_x, err_x = mapping(ticks["x"])
    to_y, err_y = mapping(ticks["y"])

    # Circles: 1.7 pt outlines, four Bezier quarters; the centre is the
    # middle of the extremes. Diamonds: four corners, centre their mean.
    kitchens = {}
    for m in re.finditer(rf"1\.7 w ({NUM}) ({NUM}) ({NUM}) RG ([-\d. mc]+?) h B", flat):
        nums = np.array(re.findall(NUM, m.group(4)), float)
        pts = nums.reshape(-1, 2)
        name = colour_of(*m.groups()[:3])
        cx, cy = (pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2
        kitchens.setdefault(name, {})["control_pt"] = [float(cx), float(cy)]
        kitchens[name]["circle_radius_pt"] = float((pts[:, 0].max() - pts[:, 0].min()) / 2)
    for m in re.finditer(rf"({NUM}) ({NUM}) ({NUM}) rg 1 j 1\.2 w (?:{NUM} ){{3}}RG (?:{NUM} ){{3}}rg "
                         rf"({NUM}) ({NUM}) m ({NUM}) ({NUM}) l ({NUM}) ({NUM}) l ({NUM}) ({NUM}) l h B", flat):
        name = colour_of(*m.groups()[:3])
        pts = np.array(m.groups()[3:], float).reshape(4, 2)
        kitchens.setdefault(name, {})["notice_pt"] = pts.mean(0).tolist()
        kitchens[name]["diamond_half_pt"] = float(np.linalg.norm(pts[0] - pts[2]) / 2)
    # Names: set in the monospace face, each after its colour.
    for m in re.finditer(rf"({NUM}) ({NUM}) ({NUM}) rg (?:1 j 1 w )?(?:{NUM} ){{3}}RG (?:{NUM} ){{3}}rg q 1 0 -0 1 ({NUM}) ({NUM}) cm "
                         rf"BT /F\d ({NUM}) Tf 0 0 Td \[ ((?:\([^)]*\) ?(?:{NUM} )?)+)\] TJ", flat):
        name = colour_of(*m.groups()[:3])
        kitchens.setdefault(name, {})["label_pt"] = [float(m.group(4)), float(m.group(5))]
        kitchens[name]["label_size"] = float(m.group(6))
        kitchens[name]["label_text"] = "".join(re.findall(r"\(([^)]*)\)", m.group(7)))
    for name, k in kitchens.items():
        k["control"] = [to_x(k["control_pt"][0]), to_y(k["control_pt"][1])]
        k["notice"] = [to_x(k["notice_pt"][0]), to_y(k["notice_pt"][1])]
        # Where the name's baseline starts, in points from the diamond.
        k["label_offset_pt"] = [k["label_pt"][0] - k["notice_pt"][0], k["label_pt"][1] - k["notice_pt"][1]]
    return dict(
        source=str(path), page_pt=[width, height], axes_pt=ax,
        xlim=[to_x(ax[0]), to_x(ax[0] + ax[2])], ylim=[to_y(ax[1]), to_y(ax[1] + ax[3])],
        xticks=sorted(v for _, v in ticks["x"]), yticks=sorted(v for _, v in ticks["y"]),
        tick_fit_error=[err_x, err_y], kitchens=kitchens,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("agents", help="behavior_agents.pdf")
    parser.add_argument("returns", help="behavior_return.pdf")
    args = parser.parse_args()
    out = {"note": "Read off the co-author's PDF panels (2026-10-06), not from experiment records.",
           "agents": read(args.agents), "return": read(args.returns)}
    OUT.write_text(json.dumps(out, indent=1))
    for panel in ("agents", "return"):
        p = out[panel]
        print(panel, "axes", [round(v, 3) for v in p["axes_pt"]], "xlim", [round(v, 5) for v in p["xlim"]],
              "ylim", [round(v, 5) for v in p["ylim"]], "fit err", p["tick_fit_error"])
        for name, k in p["kitchens"].items():
            print(f"  {name:10s} ctl {np.round(k['control'], 4)} ntc {np.round(k['notice'], 4)} "
                  f"label {k['label_text']} {np.round(k['label_offset_pt'], 3)} r {k['circle_radius_pt']:.3f} "
                  f"d {k['diamond_half_pt']:.3f}")
    print("->", OUT)


if __name__ == "__main__":
    main()
