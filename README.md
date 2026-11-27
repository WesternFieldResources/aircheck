# aircheck

Mineral maps from airborne and orbital imaging spectrometers (AVIRIS Classic, AVIRIS-NG, EMIT),
ready for QGIS. aircheck runs the bandcheck classifier on every pixel of a reflectance cube,
turns the ranked per-pixel evidence into fingerprints, segments them into mapped units, and
publishes styled GeoTIFFs and GeoPackages.

Atmospheric correction comes from DUSTRAN (radiance → reflectance), or you can start from a
provider's reflectance product.

License: MIT (`LICENSE`).

## Getting started

```
git clone https://github.com/aseever/aircheck.git
cd aircheck
pip install -r requirements.txt      # includes bandcheck from GitHub
```

Publishing styled layers needs QGIS's own Python (`publish.py`). Radiance input needs a DUSTRAN
checkout and an interpreter with its requirements (see DUSTRAN's README).

### Settings

Paths are read from `aircheck.local.json` in this folder (not tracked), then environment
variables, then defaults. See `aircheck/paths.py`:

```json
{
 "areas": "D:/maps/areas",
 "work": "D:/maps/work",
 "dustran_dir": "D:/code/DUSTRAN",
 "dustran_python": "D:/code/DUSTRAN/.venv/Scripts/python.exe",
 "dustran_data": "D:/dustran_data",
 "qgis_python": "C:/Program Files/QGIS 3.44/bin/python-qgis-ltr.bat"
}
```

## One command

```
python ops/classic_dustran.py fYYMMDDt01pNNrNN.tar.gz my_area      # AVIRIS Classic radiance
python ops/emit_dustran.py RAD.nc OBS.nc my_area                     # EMIT radiance
python ops/emit_dustran.py --nasa-rfl L2A_RFL.nc my_area             # EMIT reflectance as delivered
```

Each run unpacks the download, reads the scene geometry from its own files, computes the gas
optical depths for that geometry, corrects the scene with DUSTRAN, reports the spectrometer seam
check and the sun-photometer station check (Classic), and then runs the mapping steps below. Every choice is a flag with its default printed in
the log (`<areas>/<area>/_work/pipeline.log`).

## Step by step (from a reflectance cube)

RUN is `<areas>/<area>/_work/<flight line>`.

```
python aircheck/rank.py CUBE.hdr RUN --workers 16     # bandcheck on every pixel; minutes per line
python aircheck/fingerprint.py RUN
python aircheck/clusters.py RUN                        # family map, 24 units
python aircheck/clusters.py RUN --level species        # species map
python aircheck/signals.py RUN
python aircheck/basemap.py RUN
<QGIS python> aircheck/publish.py <areas>/<area>
```

One evidence cutoff applies everywhere (`FLOOR` in `aircheck/common.py`, 0.30): rule fits below
it count as no data. Add `--previews` to `signals.py` / `recolor.py` for PNG quicklooks.

## What lands in each area folder

```
<areas>/<area>/
  <area>_signals.gpkg       one polygon layer per mineral-system signal, styled weak/moderate/strong
  <area>_species24.tif      species-fingerprint units, palette embedded (colour key: aircheck/config/family_colors.json)
  <area>_truecolour.tif
  _work/                    runs and internals, one folder per flight line
```

## Configuration

`aircheck/config/`: `families.json` (family membership for fingerprints), `family_colors.json`,
`signals.json` (mineral-system signals), `swayze_classes.json` (the Cuprite 2 µm mineral classes
and colours of Swayze et al. 2014, *Economic Geology* 109, 1179–1221).
