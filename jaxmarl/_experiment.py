import re
from collections.abc import Mapping
from typing import Any


def _path_component(value: object) -> str:
    component = re.sub(r"[^\w.-]+", "-", str(value)).strip("-._")
    if not component:
        raise ValueError("EXPERIMENT_FOLDER must contain a path-safe character")
    return component


def experiment_folder(config: Mapping[str, Any]) -> str:
    layout = config["ENV_KWARGS"]["layout"]
    architecture = str(config["ARCHITECTURE"]).lower()
    experiment_name = config.get("EXPERIMENT_FOLDER")
    context = f"{layout}_{architecture}"
    # One map of a pool per run (11-02, the family sets): runs of one layout
    # and seed differ by map, so each keeps its own folder.
    pool_maps = (config.get("ENV_KWARGS") or {}).get("pool_maps")
    if pool_maps:
        maps = pool_maps if isinstance(pool_maps, str) else "+".join(map(str, pool_maps))
        context = f"{context}_{maps}"
    if experiment_name:
        context = f"{context}_{experiment_name}"
    label = f"{context}_seed{config['SEED']}"
    return _path_component(label)
