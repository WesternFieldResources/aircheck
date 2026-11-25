"""One combined GIS layer: regional composition (fill) + anomalies (outline + attributes).

    python aircheck/map.py RUNDIR [--units units] [--level 1] [--rgb mica,carbonate,fe-oxide]

Reads the outputs of units.py (no recomputation) and writes RUNDIR/<units>/map.gpkg,
layer "blend_map", with an embedded QGIS default style:
  fill colour  = the unit's own evidence of three families as R,G,B, each stretched 2-98 %:
                 broad same-coloured areas = regional trend, an off-colour patch = anomaly
  anomaly flag = attribute only (unit anomalous vs neighbours, here or in a coarser level)
attributes     = regional evidence per family, the unit's own top families, and for anomalies
                 what they are made of relative to their surroundings (made_of), effect and z.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import product

QML = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28" styleCategories="Symbology">
 <renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0" forceraster="0">
  <symbols>
   <symbol type="fill" name="0" alpha="1" clip_to_extent="1" force_rhr="0">
    <layer class="SimpleFill" enabled="1" pass="0" locked="0">
     <Option type="Map">
      <Option type="QString" name="color" value="128,128,128,255"/>
      <Option type="QString" name="outline_color" value="40,40,40,90"/>
      <Option type="QString" name="outline_width" value="0.1"/>
      <Option type="QString" name="outline_width_unit" value="MM"/>
      <Option type="QString" name="style" value="solid"/>
     </Option>
     <data_defined_properties>
      <Option type="Map">
       <Option type="QString" name="name" value=""/>
       <Option name="properties" type="Map">
        <Option name="fillColor" type="Map">
         <Option type="bool" name="active" value="true"/>
         <Option type="QString" name="expression" value="&quot;fill_hex&quot;"/>
         <Option type="int" name="type" value="3"/>
        </Option>
        <Option name="outlineColor" type="Map">
         <Option type="bool" name="active" value="true"/>
         <Option type="QString" name="expression" value="'40,40,40,60'"/>
         <Option type="int" name="type" value="3"/>
        </Option>
        <Option name="outlineWidth" type="Map">
         <Option type="bool" name="active" value="true"/>
         <Option type="QString" name="expression" value="0.05"/>
         <Option type="int" name="type" value="3"/>
        </Option>
       </Option>
       <Option type="QString" name="type" value="collection"/>
      </Option>
     </data_defined_properties>
    </layer>
   </symbol>
  </symbols>
 </renderer-v2>
</qgis>"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--units", default="units")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--rgb", default="mica,carbonate,fe-oxide")
    a = ap.parse_args(argv)
    import geopandas as gpd, rasterio, sqlite3
    from rasterio.features import rasterize

    ud = Path(a.run) / a.units
    g = gpd.read_file(ud / "units.gpkg", layer=f"units_L{a.level}")
    g = g[g.geometry.notna()].reset_index(drop=True)
    with rasterio.open(ud / "family_smooth.tif") as src:
        sm = src.read(); names = list(src.descriptions); T = src.transform
    # mean smoothed evidence per unit
    lab = rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=sm.shape[1:], transform=T, fill=0, dtype="int32")
    n = np.bincount(lab.ravel(), minlength=len(g) + 1)[1:]
    reg = {}
    for f, nm in enumerate(names):
        v = np.nan_to_num(sm[f]).ravel()
        reg[nm] = np.bincount(lab.ravel(), weights=v, minlength=len(g) + 1)[1:] / np.maximum(n, 1)
    for nm in names:
        if reg[nm].max() >= 0.05:
            g[f"reg_{nm}"] = reg[nm].round(3)

    # unit's own (unsmoothed) evidence: the colour, so ridges keep their own colour
    fp_tif = Path(a.run) / "fingerprint" / product(a.run, "families")
    if not fp_tif.exists():
        fp_tif = Path(a.run) / "fingerprint" / "family.tif"
    with rasterio.open(fp_tif) as src:
        fam = src.read(); fnames = list(src.descriptions)
    own = {}
    for f, nm in enumerate(fnames):
        v = np.nan_to_num(fam[f]).ravel()
        own[nm] = np.bincount(lab.ravel(), weights=v, minlength=len(g) + 1)[1:] / np.maximum(n, 1)
    for nm in fnames:
        if own[nm].max() >= 0.05:
            g[f"own_{nm}"] = own[nm].round(3)
    # colour: three families -> R,G,B from the unit's own evidence, stretched 2-98 % across units
    chans = []
    for nm in a.rgb.split(","):
        v = own.get(nm, np.zeros(len(g)))
        lo, hi = np.percentile(v, [2, 98])
        chans.append(np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1))
    rgb = (np.stack(chans, 1) * 255).astype(int)
    g["fill_hex"] = [f"{r},{gg},{b},255" for r, gg, b in rgb]

    # anomalies: this level's own flag, or centroid inside a coarser-level anomaly
    anom = gpd.read_file(ud / "units.gpkg", layer="anomalies") if "anomalies" in [l[0] for l in __import__("pyogrio").list_layers(ud / "units.gpkg")] else None
    g["anomaly"] = 0; g["anom_level"] = -1; g["made_of"] = ""; g["anom_effect"] = 0.0; g["anom_z"] = 0.0
    if anom is not None and len(anom):
        cent = g.geometry.representative_point()
        for _, r in anom.sort_values("effect").iterrows():          # strongest last so it wins
            inside = cent.within(r.geometry)
            g.loc[inside, ["anomaly", "anom_level", "made_of", "anom_effect", "anom_z"]] = [1, r["level"], r["drivers"], r["effect"], r["z"]]
    g = g.rename(columns={"top": "own_top", "drivers": "vs_neighbours"})
    keep = ["unit", "n_px", "area_m2", "elongation", "own_top", "vs_neighbours", "effect", "z", "blend_name",
            "anomaly", "anom_level", "made_of", "anom_effect", "anom_z", "fill_hex"] + [c for c in g.columns if c.startswith(("own_", "reg_")) and c != "own_top"] + ["geometry"]
    g = g[[c for c in keep if c in g.columns]]
    out = ud / "map.gpkg"
    if out.exists():
        out.unlink()
    g.to_file(out, layer="blend_map", driver="GPKG")
    # embed default QGIS style
    con = sqlite3.connect(out)
    con.execute("""CREATE TABLE IF NOT EXISTS layer_styles (id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT,
        f_table_schema TEXT, f_table_name TEXT, f_geometry_column TEXT, styleName TEXT, styleQML TEXT, styleSLD TEXT,
        useAsDefault BOOLEAN, description TEXT, owner TEXT, ui TEXT, update_time DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    con.execute("INSERT INTO layer_styles (f_table_catalog,f_table_schema,f_table_name,f_geometry_column,styleName,styleQML,styleSLD,useAsDefault,description,owner) VALUES ('','','blend_map','geom','blend_map',?, '',1,'own-composition RGB fill','')", (QML,))
    con.commit(); con.close()
    print(f"{len(g)} units, {int(g['anomaly'].sum())} inside anomalies; colour R,G,B = {a.rgb}")
    print("wrote", out)


if __name__ == "__main__":
    main()
