"""JSON configuration for the hole study, in SI units."""

import json
from pathlib import Path

from newton_demo.common import ROOT
from newton_demo.earth_articulated.config import merge


def load_config(path=None, overrides=None):
    path = Path(path or ROOT/"configs/earth_hole/target.json")
    values = json.loads(path.read_text())
    if "extends" in values:
        values = merge(load_config(path.parent/values.pop("extends")), values)
    if overrides:
        values = merge(values, overrides)
    return values
