"""ZSC-Eval's two checkpoints of a biased candidate (11-18): the final one and the mid one, the saved
checkpoint whose sparse return is nearest half the final return (extract_bias_agents_models.py). Copies
both members' final checkpoints and the mid checkpoint of member 0 (the biased agent) with their
returns into <out>, for upload_dir_artifact.py.
    python experiment/palette_1103/scripts/zsc_pick_mid.py <run save dir> <out dir>"""
import json
import shutil
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
finals = sorted(src.glob("*_vmap[01].safetensors"))
if len(finals) != 2:
    sys.exit(f"zsc_pick_mid: expected the two members' final checkpoints in {src}, found {len(finals)}")
final_return = json.loads(finals[0].with_suffix(".json").read_text())["sparse_episode_return"]
saved = []
for p in src.glob("*_vmap0_update*.json"):
    r = json.loads(p.read_text())["sparse_episode_return"]
    if r is not None:
        saved.append((abs(r - final_return / 2), r, p))
if not saved:
    sys.exit(f"zsc_pick_mid: no saved checkpoints with returns in {src}")
_, mid_return, mid = min(saved, key=lambda t: t[0])
out.mkdir(parents=True, exist_ok=True)
for p in [*finals, mid.with_suffix(".safetensors")]:
    for f in (p, p.with_suffix(".json")):
        shutil.copy2(f, out / f.name)
for cfg in src.glob("*_config.yaml"):
    shutil.copy2(cfg, out / cfg.name)
(out / "zsc_pick.json").write_text(json.dumps({"final_return": final_return, "mid_return": mid_return, "mid": mid.stem}))
print(f"final {final_return:.1f}, mid {mid.stem} ({mid_return:.1f})")
