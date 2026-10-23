"""One sheet of the fifteen V2 cells: kitchens down, edits across.

Phase A is the handcrafted V2 layout, phase B the frozen draw. These are the
handcrafted coordination challenges of the V2 paper, less Grounded
Coordination Simple, which is Test-Time Simple once its button indicator is a
blocker.

    python experiment/shift_diagnostic/render_v2_kitchens.py
"""
import sys
from pathlib import Path

sys.path.insert(0, "scripts/overcooked_v3")
sys.path.insert(0, "experiment/shift_diagnostic")
from render_designed_kitchens import packed_sheet
from render_observer_layouts import _pair_sheet, _render_layout

MAPS = ("grounded_coord_ring", "test_time_simple", "test_time_wide",
        "demo_cook_simple", "demo_cook_wide")
KINDS = ("block", "swap", "remove")
TILE = 40


def main():
    rows = tuple(tuple(f"{m}_{k}" for k in KINDS) for m in MAPS)
    sheets = {}
    for row in rows:
        for title in row:
            sheets[title] = _pair_sheet(title, _render_layout(f"rs_v2_{title}", TILE, 0))
            print("rendered", title)
    out = Path("outputs/slides/assets/layouts_v2map_drawn.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    packed_sheet(sheets, rows).save(out, dpi=(200, 200))
    print("wrote", out)


if __name__ == "__main__":
    main()
