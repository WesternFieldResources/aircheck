"""Where aircheck finds its neighbours and writes its outputs.

Each setting comes from, in order: `aircheck.local.json` in the repository root (not tracked by
git), an environment variable, or the default below.

    key              env variable         default
    areas            AIRCHECK_AREAS       ./areas              finished map folders, one per area
    work             AIRCHECK_WORK        ./work               unpacked downloads, converted granules
    dustran_dir      DUSTRAN_DIR          ../DUSTRAN           DUSTRAN checkout
    dustran_python   DUSTRAN_PYTHON       this Python          interpreter with DUSTRAN's requirements
    dustran_data     DUSTRAN_DATA         ~/dustran_data       DUSTRAN data folder (gas optical depths, cubes)
    qgis_python      AIRCHECK_QGIS        python-qgis          QGIS Python launcher, for publish.py
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_DEFAULTS = {"areas": ROOT / "areas", "work": ROOT / "work", "dustran_dir": ROOT.parent / "DUSTRAN",
             "dustran_python": sys.executable, "dustran_data": Path.home() / "dustran_data",
             "qgis_python": "python-qgis"}
_ENV = {"areas": "AIRCHECK_AREAS", "work": "AIRCHECK_WORK", "dustran_dir": "DUSTRAN_DIR",
        "dustran_python": "DUSTRAN_PYTHON", "dustran_data": "DUSTRAN_DATA", "qgis_python": "AIRCHECK_QGIS"}


def setting(key):
    local = ROOT / "aircheck.local.json"
    if local.exists():
        v = json.loads(local.read_text(encoding="utf-8")).get(key)
        if v:
            return v
    return os.environ.get(_ENV[key]) or str(_DEFAULTS[key])


AREAS = Path(setting("areas"))
WORK = Path(setting("work"))
DUSTRAN = Path(setting("dustran_dir"))
DPY = setting("dustran_python")
DUSTRAN_DATA = Path(setting("dustran_data"))
QGIS = setting("qgis_python")
