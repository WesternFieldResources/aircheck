"""Publish an area: the few files you add to a QGIS project, at the top of the area folder.

    <QGIS python> aircheck/publish.py AREADIR [AREADIR ...] [--style-only]

--style-only rewrites just the signal colours/style stored in the area's *_signals.gpkg files (works while QGIS
has it open; re-add the layer or reload its default style to see it).

AREADIR = <areas>/<area>, with its runs in AREADIR/_work/<flight line>/. Writes, per
flight line (names carry the flight, <area>_<flight>_..., when an area has more than one line;
lines are never merged, since they can be years apart):
    <area>_signals.gpkg     ONE layer, <area>_signals: lit areas of every signal, with fields signal,
                            label, strength (1 weak / 2 moderate / 3 strong), level. Its stored style
                            gives one legend checkbox per signal (its colour) with weak / moderate / strong
                            children at increasing opacity,
                            applied automatically on add. Transparent outside the polygons.
    <area>_family24.tif     cluster maps (palette embedded)
    <area>_species24.tif
    <area>_truecolour.tif
Needs QGIS's Python (GDAL/OGR + PyQGIS for the stored styles).
"""
import json, shutil, sys
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr
gdal.UseExceptions(); ogr.UseExceptions()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import product

CFG = Path(__file__).resolve().parent / "config" / "signals.json"
LEVELS = [(0.05, "weak"), (0.30, "moderate"), (0.60, "strong")]     # evidence thresholds -> strength 1..3
MIN_PX = 4                                                          # drop specks smaller than this


def mosaic(srcs, dst):
    if len(srcs) == 1:
        shutil.copyfile(srcs[0], dst)
    else:
        gdal.Warp(str(dst), [str(s) for s in srcs], format="GTiff", creationOptions=["COMPRESS=DEFLATE"])


def polygonize(src_tifs, name, label, lyr_out):
    """Strength classes of one signal -> polygons appended to the shared signals layer."""
    tmp = gdal.Warp("/vsimem/sig.tif", [str(s) for s in src_tifs], format="GTiff") if len(src_tifs) > 1         else gdal.Open(str(src_tifs[0]))
    a = tmp.GetRasterBand(1).ReadAsArray().astype(np.float32)
    cls = np.zeros(a.shape, np.uint8)
    for k, (t, _) in enumerate(LEVELS, 1):
        cls[np.nan_to_num(a) >= t] = k
    mem = gdal.GetDriverByName("MEM").Create("", a.shape[1], a.shape[0], 1, gdal.GDT_Byte)
    mem.SetGeoTransform(tmp.GetGeoTransform()); mem.SetProjection(tmp.GetProjection())
    b = mem.GetRasterBand(1); b.WriteArray(cls); b.SetNoDataValue(0)
    gdal.SieveFilter(b, b.GetMaskBand(), b, MIN_PX, 8)
    scratch = ogr.GetDriverByName("Memory").CreateDataSource("")
    tl = scratch.CreateLayer("t", lyr_out.GetSpatialRef(), ogr.wkbPolygon)
    tl.CreateField(ogr.FieldDefn("strength", ogr.OFTInteger))
    gdal.Polygonize(b, b.GetMaskBand(), tl, 0, [], callback=None)
    defn = lyr_out.GetLayerDefn(); n = 0
    lyr_out.StartTransaction()
    for f in tl:
        k = f.GetField("strength")
        o = ogr.Feature(defn); o.SetGeometry(f.GetGeometryRef())
        o.SetField("signal", name); o.SetField("label", label)
        o.SetField("strength", k); o.SetField("level", LEVELS[k - 1][1])
        lyr_out.CreateFeature(o); n += 1
    lyr_out.CommitTransaction()
    if len(src_tifs) > 1:
        gdal.Unlink("/vsimem/sig.tif")
    return n


def style_layer(gpkg, layer, cfg):
    """Rule-based style stored as the layer default: one checkbox per signal (its colour), each with
    weak / moderate / strong children drawn at increasing opacity. Experimental signals start off."""
    from qgis.core import QgsApplication, QgsVectorLayer, QgsRuleBasedRenderer, QgsFillSymbol
    global _QGS
    if "_QGS" not in globals():
        _QGS = QgsApplication([], False); _QGS.initQgis()
    lyr = QgsVectorLayer(f"{gpkg}|layername={layer}", layer, "ogr")
    root = QgsRuleBasedRenderer.Rule(None)
    for name, c in cfg.items():
        r, g, b = c.get("color", [255, 255, 255])
        parent = QgsRuleBasedRenderer.Rule(None, filterExp=f"\"signal\" = '{name}'", label=c.get("label", name))
        parent.setActive(c.get("in_heat", True) is not False)
        for k, (_, lvl) in enumerate(LEVELS, 1):
            alpha = (110, 190, 255)[k - 1]
            sym = QgsFillSymbol.createSimple({"color": f"{r},{g},{b},{alpha}", "outline_style": "no"})
            parent.appendChild(QgsRuleBasedRenderer.Rule(sym, filterExp=f"\"strength\" = {k}", label=lvl))
        root.appendChild(parent)
    lyr.setRenderer(QgsRuleBasedRenderer(root))
    lyr.saveStyleToDatabase(layer, "signals: one checkbox per signal; weak/moderate/strong by opacity", True, "")


def publish(area, cfg):
    """Write each flight line's files separately (lines from different years are never merged)."""
    work = area / "_work"
    flights = sorted(p for p in work.iterdir() if (p / "meta.json").exists())
    if not flights:
        print(f"skip {area}: no runs in {work}"); return []
    for old in area.glob(f"{area.name}_*"):          # replace this area's previously published files
        if old.is_file():
            old.unlink()
    done = []
    for fl in flights:
        stem = area.name if len(flights) == 1 else f"{area.name}_{fl.name}"
        out = lambda label: area / f"{stem}_{label}"
        srs_wkt = gdal.Open(str(fl / product(fl, "basemap"))).GetProjection()
        gpkg, layer = out("signals.gpkg"), f"{stem}_signals"
        ds = ogr.GetDriverByName("GPKG").CreateDataSource(str(gpkg))
        lyr = ds.CreateLayer(layer, osr.SpatialReference(wkt=srs_wkt), ogr.wkbPolygon)
        for fname, ftype in (("signal", ogr.OFTString), ("label", ogr.OFTString),
                             ("strength", ogr.OFTInteger), ("level", ogr.OFTString)):
            lyr.CreateField(ogr.FieldDefn(fname, ftype))
        for name, c in cfg.items():
            src = fl / "signals" / product(fl, name)
            if src.exists():
                print(f"  {fl.name} {name}: {polygonize([src], name, c.get('label', name), lyr)} polygons", flush=True)
        lyr = None; ds = None
        for c in ("family24", "species24"):
            src = fl / c / product(fl, c)
            if src.exists():
                shutil.copyfile(src, out(f"{c}.tif"))
        b = fl / product(fl, "basemap")
        if b.exists():
            shutil.copyfile(b, out("truecolour.tif"))
        done.append((gpkg, layer))
    print("published", area, "->", ", ".join(sorted(p.name for p in area.glob(f"{area.name}_*"))), flush=True)
    return done


def main(argv=None):
    args = list(argv or sys.argv[1:])
    style_only = "--style-only" in args       # recolour only: rewrite the stored style, keep the polygons
    areas = [Path(p).resolve() for p in args if p != "--style-only"]
    cfg = {k: v for k, v in json.loads(CFG.read_text()).items() if not k.startswith("_")}
    if style_only:
        gpkgs = [(g, g.stem) for a in areas for g in sorted(a.glob(f"{a.name}*_signals.gpkg"))]
    else:
        gpkgs = [g for area in areas for g in publish(area, cfg)]
    # Styles last: PyQGIS often crashes on shutdown, after everything else is written.
    for g, layer in gpkgs:
        style_layer(str(g), layer, cfg)
        print("styled", g, flush=True)


if __name__ == "__main__":
    main()
