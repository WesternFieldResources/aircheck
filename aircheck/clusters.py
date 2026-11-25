"""Mineral-share fingerprints -> continuum + SLIC/k-means fingerprint clusters (one GIS map).

    python aircheck/clusters.py RUNDIR [--level family] [--k 24] [--cell 3] [--compactness .05]

Fingerprint: per pixel, every matching mineral's evidence (rank-weighted fit, from
fingerprint/fingerprint.npz "species"), normalised to shares summing to 100 %. These are
shares of spectral evidence, not mineral abundances.
Continuum:   Hellinger distance between a pixel's fingerprint and the mean of its 8 neighbours
             (0 = same blend as surroundings, 1 = nothing in common).
Clusters:    SLIC cells on sqrt(shares) (k-means in fingerprint + x,y -> Voronoi-like cells
             following blend boundaries), then k-means on cell fingerprints; k chosen by the
             best silhouette in [kmin, kmax]. Colours follow the clusters' position along the
             main axis of variation, so similar blends get similar colours.

Writes RUNDIR/<level><k>[_TAG]/ (e.g. family24, species24): <area>_<flight>_family24.tif (every pixel assigned to its nearest cluster
fingerprint, with colours) and <area>_<flight>_family24_legend.csv. With --extras also: ..._cells.tif (per SLIC cell),
..._continuum.tif, clusters.gpkg (one polygon per cell), preview.png.
"""
import argparse, colorsys, csv, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import low_priority, transform_crs, write_tif, product


def describe(share, names, top=6, floor=0.03):
    o = np.argsort(-share)
    return ", ".join(f"{names[i]} {100 * share[i]:.0f}%" for i in o[:top] if share[i] >= floor)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--fp", default="fingerprint")
    ap.add_argument("--cell", type=float, default=3); ap.add_argument("--compactness", type=float, default=0.05)
    ap.add_argument("--tag", default="")
    ap.add_argument("--level", choices=["species", "family"], default="family",
                    help="fingerprint entries: individual minerals, or families from aircheck/config/families.json")
    ap.add_argument("--extras", action="store_true",
                    help="also write cluster.tif, continuum.tif, clusters.gpkg, preview.png")
    ap.add_argument("--k", type=int, default=24,
                    help="number of clusters; 0 = search --kmin..--kmax by silhouette (it tends to pick the minimum)")
    ap.add_argument("--kmin", type=int, default=10); ap.add_argument("--kmax", type=int, default=80)
    a = ap.parse_args(argv)
    low_priority()
    run = Path(a.run); meta = json.loads((run / "meta.json").read_text())
    d = np.load(run / a.fp / "fingerprint.npz")
    ev = d[a.level].astype(np.float32); names = [str(x) for x in d[f"{a.level}_names"]]
    valid, empty = d["valid"], d["empty"]
    H, W, S = ev.shape
    tot = ev.sum(-1, keepdims=True)
    use = valid & ~empty & (tot[..., 0] > 0)
    share = np.where(use[..., None], ev / np.maximum(tot, 1e-9), 0).astype(np.float32)
    X = np.sqrt(share)                                    # Hellinger space: Euclid/sqrt2 = Hellinger distance
    # Output folder is named for what it is: family24, species24 (k=0 -> familyauto), plus _TAG.
    out = run / (f"{a.level}{a.k if a.k else 'auto'}" + (f"_{a.tag}" if a.tag else "")); out.mkdir(exist_ok=True)

    # continuum: distance to 8-neighbour mean fingerprint
    k = np.ones((3, 3), np.float32); k[1, 1] = 0
    wsum = ndimage.convolve(use.astype(np.float32), k, mode="constant")
    nb = np.stack([ndimage.convolve(share[..., s], k, mode="constant") for s in range(S)], -1) / np.maximum(wsum[..., None], 1e-9)
    cont = np.sqrt(((X - np.sqrt(nb)) ** 2).sum(-1) / 2)
    cont = np.where(use & (wsum > 0), cont, np.nan).astype(np.float32)

    # SLIC cells
    from skimage.segmentation import slic
    # No mask= on purpose: skimage's masked SLIC seeds its cells with an all-pairs distance
    # matrix (n_cells^2 floats: 102 GiB at 2100 rows). Unmasked SLIC seeds on a grid (linear
    # memory). Unusable pixels are all-zero in X, so cells separate from them on their own;
    # whatever leaks in is dropped and the labels are renumbered.
    cells = slic(X, n_segments=max(2, int(H * W / a.cell ** 2)), compactness=a.compactness, channel_axis=-1,
                 start_label=1, convert2lab=False, enforce_connectivity=True).astype(np.int32)
    cells[~use] = 0
    keep = np.unique(cells[cells > 0])
    renum = np.zeros(cells.max() + 1, np.int32); renum[keep] = np.arange(1, keep.size + 1)
    cells = renum[cells]
    print(f"SLIC: {keep.size} cells", flush=True)
    if keep.size < 2:
        # Nothing (or almost nothing) reached the evidence cutoff: write an all-empty map, no clusters.
        write_tif(out / product(run, out.name), np.zeros((H, W), np.uint16), meta, nodata=0)
        (out / product(run, out.name + "_legend", ".csv")).write_text("cluster,pixels,share,families,fingerprint,r,g,b\n")
        print(f"only {int(use.sum())} px above the evidence cutoff; wrote an empty map to {out}")
        return
    C = cells.max(); lab = cells.ravel()
    npx = np.bincount(lab, minlength=C + 1)[1:]
    cshare = np.stack([np.bincount(lab, weights=share[..., s].ravel(), minlength=C + 1)[1:] for s in range(S)], 1) / np.maximum(npx[:, None], 1)
    ok = npx > 0
    CX = np.sqrt(cshare)

    # k-means, k chosen by silhouette
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    rng = np.random.default_rng(0); samp = rng.choice(np.nonzero(ok)[0], min(ok.sum(), 5000), replace=False)
    scores = []
    ks = [min(a.k, int(ok.sum()) - 1)] if a.k > 0 else range(a.kmin, min(a.kmax, ok.sum() - 1) + 1, 2)
    ks = [kk for kk in ks if kk >= 2] or [2]      # small scenes: never ask for more clusters than cells
    for kk in ks:
        km = KMeans(kk, n_init=3, random_state=0).fit(CX[ok], sample_weight=npx[ok])
        lbl = np.zeros(C, int); lbl[ok] = km.labels_
        scores.append((silhouette_score(CX[samp], lbl[samp]), kk, km))
    sil, K, km = max(scores, key=lambda t: t[0])
    print(f"{use.sum()} px, {C} cells; k chosen = {K} (silhouette {sil:.3f}); tried " +
          ", ".join(f"{kk}:{s:.2f}" for s, kk, _ in scores))
    clbl = np.zeros(C, int); clbl[ok] = km.labels_

    # cluster fingerprints, ordered/coloured along main axis of variation
    cent = np.stack([np.average(cshare[clbl == c], 0, weights=npx[clbl == c]) for c in range(K)])
    from sklearn.decomposition import PCA
    pc = PCA(2).fit_transform(np.sqrt(cent))
    order = np.argsort(pc[:, 0]); rank = np.empty(K, int); rank[order] = np.arange(K)
    p1 = (pc[:, 1] - pc[:, 1].min()) / max(np.ptp(pc[:, 1]), 1e-9)
    cols = {}
    for c in range(K):
        h = 0.8 * rank[c] / max(K - 1, 1)                 # hue walks the main axis (red -> blue/violet)
        cols[c] = tuple(int(255 * x) for x in colorsys.hsv_to_rgb(h, 0.55 + 0.4 * p1[c], 0.95 - 0.3 * (1 - p1[c])))
    newid = rank + 1                                       # cluster ids follow the continuum order
    share_px = npx.astype(float)
    cl_px = np.zeros((H, W), np.uint16); m = cells > 0; cl_px[m] = newid[clbl[cells[m] - 1]]
    # per-pixel assignment at full resolution: nearest cluster fingerprint (Hellinger)
    sc = np.sqrt(cent).astype(np.float32)
    px = np.zeros((H, W), np.uint16)
    Xu = X[use]
    best = np.full(len(Xu), np.inf, np.float32); arg = np.zeros(len(Xu), int)
    for c in range(K):
        dd = ((Xu - sc[c]) ** 2).sum(1)
        better = dd < best; best[better] = dd[better]; arg[better] = c
    px[use] = newid[arg]

    # outputs
    T, crs = transform_crs(meta)
    if a.extras:
        write_tif(out / product(run, out.name + "_continuum"), cont, meta, nodata=np.nan)
        write_tif(out / product(run, out.name + "_cells"), cl_px, meta, nodata=0)
    write_tif(out / product(run, out.name), px, meta, nodata=0)
    import rasterio
    for fn in ((product(run, out.name + "_cells"), product(run, out.name)) if a.extras else (product(run, out.name),)):
        with rasterio.open(out / fn, "r+") as s:
            s.write_colormap(1, {0: (0, 0, 0, 0), **{int(newid[c]): (*cols[c], 255) for c in range(K)}})
    legend = []
    for c in range(K):
        legend.append(dict(cluster=int(newid[c]), pixels=int(share_px[clbl == c].sum()),
                           share=round(float(share_px[clbl == c].sum() / share_px.sum()), 4),
                           fingerprint=describe(cent[c], names), r=cols[c][0], g=cols[c][1], b=cols[c][2]))
    legend.sort(key=lambda r: r["cluster"])
    with open(out / product(run, out.name + "_legend", ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(legend[0])); w.writeheader(); w.writerows(legend)

    import recolor                                         # shared family colour key (species shades for --level species)
    recolor.main([str(run), out.name, "--by", a.level])
    if not a.extras:
        print("legend:")
        for r in legend:
            print(f"  {r['cluster']:3d} {r['share']:6.1%}  {r['fingerprint']}")
        print("wrote", out)
        return
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union
    geoms = {}
    for geom, v in shapes(cells, mask=cells > 0, transform=T):
        geoms.setdefault(int(v), []).append(shape(geom))
    cmean = np.bincount(lab, weights=np.nan_to_num(cont).ravel(), minlength=C + 1)[1:] / np.maximum(npx, 1)
    rows, gl = [], []
    leg = {r["cluster"]: r for r in legend}
    for ci in range(C):
        if not ok[ci] or (ci + 1) not in geoms:
            continue
        cid = int(newid[clbl[ci]])
        rows.append(dict(cell=ci + 1, cluster=cid, cluster_fingerprint=leg[cid]["fingerprint"],
                         cell_fingerprint=describe(cshare[ci], names), n_px=int(npx[ci]),
                         continuum=round(float(cmean[ci]), 3),
                         fill=f"{cols[clbl[ci]][0]},{cols[clbl[ci]][1]},{cols[clbl[ci]][2]},255"))
        gl.append(unary_union(geoms[ci + 1]))
    g = gpd.GeoDataFrame(rows, geometry=gl, crs=crs)
    gp = out / "clusters.gpkg"
    if gp.exists():
        gp.unlink()
    g.to_file(gp, layer="fingerprint_clusters", driver="GPKG")
    import sqlite3
    qml = (Path(__file__).resolve().parent / "map.py").read_text().split('QML = """')[1].split('"""')[0]
    qml = qml.replace("&quot;fill_hex&quot;", "&quot;fill&quot;").replace(
        """if(&quot;anomaly&quot;=1,'255,255,0,255','40,40,40,90')""", "'40,40,40,40'").replace(
        """if(&quot;anomaly&quot;=1,0.8,0.1)""", "0.05")
    con = sqlite3.connect(gp)
    con.execute("""CREATE TABLE IF NOT EXISTS layer_styles (id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT,
        f_table_schema TEXT, f_table_name TEXT, f_geometry_column TEXT, styleName TEXT, styleQML TEXT, styleSLD TEXT,
        useAsDefault BOOLEAN, description TEXT, owner TEXT, ui TEXT, update_time DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    con.execute("INSERT INTO layer_styles (f_table_catalog,f_table_schema,f_table_name,f_geometry_column,styleName,styleQML,styleSLD,useAsDefault,description,owner) VALUES ('','','fingerprint_clusters','geom','clusters',?,'',1,'cluster colours','')", (qml,))
    con.commit(); con.close()

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        lut = np.zeros((K + 1, 3), np.uint8)
        for c in range(K):
            lut[newid[c]] = cols[c]
        img = lut[cl_px]; img[~use] = 255
        fig, ax = plt.subplots(2, 1, figsize=(14, 11))
        ax[0].imshow(img, interpolation="nearest"); ax[0].set_title(f"{K} fingerprint clusters (colour = position along the main blend axis)")
        im = ax[1].imshow(cont, cmap="magma", vmin=0, vmax=np.nanpercentile(cont, 99), interpolation="nearest"); ax[1].set_title("continuum: change vs neighbours")
        fig.colorbar(im, ax=ax[1], shrink=.6)
        for x in ax: x.set_xticks([]); x.set_yticks([])
        fig.savefig(out / "preview.png", dpi=100, bbox_inches="tight")
    except ImportError:
        pass
    print("legend:")
    for r in legend:
        print(f"  {r['cluster']:3d} {r['share']:6.1%}  {r['fingerprint']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
