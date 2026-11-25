"""Curves-only clustering: no measurement, no interpretation. Control for the classifier map.

    python aircheck/curves.py RUNDIR [--compare clusters_fine] [--cell 3] [--compactness .05]

Uses exactly the pixels of the classifier run (RUNDIR fingerprint mask) and the same pipeline
as clusters.py, so the two maps compare like for like.

1. Read the reflectance curves straight from the cube (bands flagged bad in the header dropped).
2. Shape only: divide each curve by its own mean (removes brightness / slope lighting).
3. Noise cancellation: MNF (minimum noise fraction). Noise covariance from the difference of
   horizontally adjacent pixels; components kept while their signal-to-noise eigenvalue >= --min-snr.
   Purely statistical; no spectral knowledge.
4. SLIC cells -> k-means (k by silhouette in [kmin, kmax]) -> per-pixel nearest-cluster layer.
5. Compare with the classifier clusters: NMI / adjusted Rand + overlap table.

Writes RUNDIR/curves/: cluster.tif, cluster_pixel.tif, clusters.gpkg, legend.csv
(cluster mean brightness), cluster_spectra.csv + .png (mean shape per cluster),
comparison.csv, preview.png, settings.json
"""
import argparse, colorsys, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import transform_crs, write_tif, product
from rank import open_cube, pixel_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--fp", default="fingerprint")
    ap.add_argument("--compare", default="clusters_fine")
    ap.add_argument("--cell", type=float, default=3); ap.add_argument("--compactness", type=float, default=0.05)
    ap.add_argument("--kmin", type=int, default=10); ap.add_argument("--kmax", type=int, default=80)
    ap.add_argument("--min-snr", type=float, default=2.0); ap.add_argument("--max-comp", type=int, default=40)
    a = ap.parse_args(argv)
    run = Path(a.run); meta = json.loads((run / "meta.json").read_text())
    d = np.load(run / a.fp / "fingerprint.npz")
    use = d["valid"] & ~d["empty"]                                     # identical pixel set
    r0, r1 = meta["rows"]; c0, c1 = meta["cols"]
    H, W = use.shape

    mm, il, wl, bbl, hdr, _ = open_cube(meta["hdr"])
    o = np.argsort(wl, kind="stable"); keep, last = [], -1.0
    for i in o:
        if bbl[i] > 0 and wl[i] > last:
            keep.append(i); last = wl[i]
    keep = np.array(keep)
    cube = np.empty((H, W, len(keep)), np.float32)
    for rr in range(r0, r1, 50):
        blk = pixel_rows(mm, il, rr, min(rr + 50, r1))[:, c0:c1][:, :, keep]
        cube[rr - r0: rr - r0 + blk.shape[0]] = blk * meta.get("scale", 1.0)
    bad = ~np.isfinite(cube) | (cube < -1) | (cube > 5)
    cube[bad] = np.nan
    use = use & ~np.isnan(cube).any(-1)
    print(f"{use.sum()} px, {len(keep)} bands")

    # 2. shape only
    shape = cube / np.nanmean(cube, -1, keepdims=True)
    shape[~use] = 0

    # 3. MNF
    Xs = shape[use].astype(np.float64)
    mu = Xs.mean(0)
    pair = use[:, :-1] & use[:, 1:]
    dn = (shape[:, 1:][pair] - shape[:, :-1][pair]).astype(np.float64)
    Sn = np.cov(dn, rowvar=False) / 2 + 1e-12 * np.eye(len(keep))
    Ss = np.cov(Xs, rowvar=False)
    from scipy.linalg import eigh
    lam, V = eigh(Ss, Sn)                                  # generalized: Ss v = lam Sn v
    o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
    nk = int(min(a.max_comp, max(3, (lam >= a.min_snr).sum())))
    print(f"MNF: kept {nk} components (SNR eigenvalues {lam[0]:.0f} ... {lam[nk-1]:.1f}; next {lam[nk]:.2f})")
    Z = (Xs - mu) @ V[:, :nk]                              # unit noise variance per component
    feat = np.zeros((H, W, nk), np.float32); feat[use] = Z / np.sqrt((Z ** 2).sum(1).mean())  # overall RMS 1

    # 4. SLIC -> k-means -> per-pixel
    from skimage.segmentation import slic
    cells = slic(feat, n_segments=max(2, int(use.sum() / a.cell ** 2)), compactness=a.compactness, channel_axis=-1,
                 mask=use, start_label=1, convert2lab=False, enforce_connectivity=True).astype(np.int32)
    C = cells.max(); lab = cells.ravel()
    npx = np.bincount(lab, minlength=C + 1)[1:]
    cf = np.stack([np.bincount(lab, weights=feat[..., j].ravel(), minlength=C + 1)[1:] for j in range(nk)], 1) / np.maximum(npx[:, None], 1)
    ok = npx > 0
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    rng = np.random.default_rng(0); samp = rng.choice(np.nonzero(ok)[0], min(ok.sum(), 5000), replace=False)
    scores = []
    for kk in range(a.kmin, min(a.kmax, ok.sum() - 1) + 1, 2):
        km = KMeans(kk, n_init=3, random_state=0).fit(cf[ok], sample_weight=npx[ok])
        lbl = np.zeros(C, int); lbl[ok] = km.labels_
        scores.append((silhouette_score(cf[samp], lbl[samp]), kk, km))
    sil, K, km = max(scores, key=lambda t: t[0])
    print(f"{C} cells; k chosen = {K} (silhouette {sil:.3f}); tried " + ", ".join(f"{kk}:{s:.2f}" for s, kk, _ in scores))
    clbl = np.zeros(C, int); clbl[ok] = km.labels_
    cent = km.cluster_centers_
    from sklearn.decomposition import PCA
    pc = PCA(2).fit_transform(cent)
    order = np.argsort(pc[:, 0]); rank = np.empty(K, int); rank[order] = np.arange(K); newid = rank + 1
    p1 = (pc[:, 1] - pc[:, 1].min()) / max(np.ptp(pc[:, 1]), 1e-9)
    cols = {c: tuple(int(255 * x) for x in colorsys.hsv_to_rgb(0.8 * rank[c] / max(K - 1, 1), 0.55 + 0.4 * p1[c], 0.95 - 0.3 * (1 - p1[c]))) for c in range(K)}
    cl = np.zeros((H, W), np.uint16); m = cells > 0; cl[m] = newid[clbl[cells[m] - 1]]
    fu = feat[use]; best = np.full(len(fu), np.inf); arg = np.zeros(len(fu), int)
    for c in range(K):
        dd = ((fu - cent[c]) ** 2).sum(1); b = dd < best; best[b] = dd[b]; arg[b] = c
    px = np.zeros((H, W), np.uint16); px[use] = newid[arg]

    out = run / "curves"; out.mkdir(exist_ok=True)
    T, crs = transform_crs(meta)
    import rasterio
    for fn, arr in ((product(run, "curves_cells"), cl), (product(run, "curves"), px)):
        write_tif(out / fn, arr, meta, nodata=0)
        with rasterio.open(out / fn, "r+") as s:
            s.write_colormap(1, {0: (0, 0, 0, 0), **{int(newid[c]): (*cols[c], 255) for c in range(K)}})

    # cluster mean shapes and brightness
    bright = np.nanmean(cube, -1)
    wlk = wl[keep]
    rows, spec = [], {}
    for c in range(K):
        sel = px == newid[c]
        spec[int(newid[c])] = shape[sel].mean(0)
        rows.append(dict(cluster=int(newid[c]), pixels=int(sel.sum()), share=round(float(sel.sum() / use.sum()), 4),
                         mean_reflectance=round(float(np.nanmean(bright[sel])), 3), r=cols[c][0], g=cols[c][1], b=cols[c][2]))
    rows.sort(key=lambda r: r["cluster"])
    with open(out / "legend.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(out / "cluster_spectra.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["wavelength_um"] + [f"cluster_{k}" for k in sorted(spec)])
        for j, x in enumerate(wlk):
            w.writerow([round(float(x), 4)] + [round(float(spec[k][j]), 4) for k in sorted(spec)])

    # polygons (SLIC cells)
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import shape as shp
    from shapely.ops import unary_union
    geoms = {}
    for geom, v in shapes(cells, mask=cells > 0, transform=T):
        geoms.setdefault(int(v), []).append(shp(geom))
    recs, gl = [], []
    for ci in range(C):
        if ok[ci] and (ci + 1) in geoms:
            cid = int(newid[clbl[ci]]); col = cols[clbl[ci]]
            recs.append(dict(cell=ci + 1, cluster=cid, n_px=int(npx[ci]), fill=f"{col[0]},{col[1]},{col[2]},255"))
            gl.append(unary_union(geoms[ci + 1]))
    gp = out / "clusters.gpkg"
    if gp.exists():
        gp.unlink()
    gpd.GeoDataFrame(recs, geometry=gl, crs=crs).to_file(gp, layer="curve_clusters", driver="GPKG")
    import sqlite3
    qml = (Path(__file__).resolve().parent / "map.py").read_text().split('QML = """')[1].split('"""')[0]
    for old, new in (("&quot;fill_hex&quot;", "&quot;fill&quot;"),):
        qml = qml.replace(old, new)
    import re
    qml = re.sub(r'(name="outlineColor".*?name="expression" value=")[^"]*(")', r"\1'40,40,40,40'\2", qml, flags=re.S)
    qml = re.sub(r'(name="outlineWidth".*?name="expression" value=")[^"]*(")', r"\g<1>0.05\2", qml, flags=re.S)
    con = sqlite3.connect(gp)
    con.execute("""CREATE TABLE IF NOT EXISTS layer_styles (id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT,
        f_table_schema TEXT, f_table_name TEXT, f_geometry_column TEXT, styleName TEXT, styleQML TEXT, styleSLD TEXT,
        useAsDefault BOOLEAN, description TEXT, owner TEXT, ui TEXT, update_time DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    con.execute("INSERT INTO layer_styles (f_table_catalog,f_table_schema,f_table_name,f_geometry_column,styleName,styleQML,styleSLD,useAsDefault,description,owner) VALUES ('','','curve_clusters','geom','clusters',?,'',1,'cluster colours','')", (qml,))
    con.commit(); con.close()

    # 5. compare with classifier clusters
    cmp_path = run / a.compare / product(run, a.compare)
    if cmp_path.exists():
        from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
        with rasterio.open(cmp_path) as s:
            other = s.read(1)
        both = use & (other > 0)
        x, y = px[both], other[both]
        nmi = normalized_mutual_info_score(y, x); ari = adjusted_rand_score(y, x)
        rng2 = np.random.default_rng(1); perm = rng2.permutation(len(x))
        nmi0 = normalized_mutual_info_score(y, x[perm])
        print(f"vs classifier ({a.compare}): NMI {nmi:.3f} (shuffled baseline {nmi0:.3f}), adjusted Rand {ari:.3f}")
        ko, kc = int(y.max()), int(x.max())
        tab = np.zeros((kc + 1, ko + 1), int); np.add.at(tab, (x, y), 1)
        with open(out / "comparison.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([f"NMI={nmi:.3f}", f"NMI_shuffled={nmi0:.3f}", f"ARI={ari:.3f}"])
            w.writerow(["curve_cluster", "pixels"] + [f"classifier_{j}" for j in range(1, ko + 1)])
            for i in range(1, kc + 1):
                tot = tab[i].sum()
                w.writerow([i, tot] + [f"{100 * tab[i, j] / max(tot, 1):.0f}%" for j in range(1, ko + 1)])
        print("curve cluster -> top classifier clusters (share of its pixels):")
        for i in range(1, kc + 1):
            tot = tab[i].sum(); top = np.argsort(-tab[i])[:3]
            print(f"  {i:3d} ({tot:6d} px): " + ", ".join(f"#{j} {100 * tab[i, j] / max(tot, 1):.0f}%" for j in top if tab[i, j]))

    (out / "settings.json").write_text(json.dumps(dict(vars(a), mnf_components=nk, k=K, silhouette=round(float(sil), 3)), indent=1))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        lut = np.full((K + 1, 3), 255, np.uint8)
        for c in range(K):
            lut[newid[c]] = cols[c]
        fig, ax = plt.subplots(2, 1, figsize=(14, 11))
        ax[0].imshow(lut[px], interpolation="nearest"); ax[0].set_title(f"curves only: {K} clusters (per pixel)"); ax[0].axis("off")
        for k in sorted(spec):
            c = [c for c in range(K) if newid[c] == k][0]
            ax[1].plot(wlk, spec[k], color=np.array(cols[c]) / 255, label=str(k), lw=1)
        ax[1].set_xlabel("wavelength (um)"); ax[1].set_ylabel("reflectance / own mean"); ax[1].legend(ncol=10, fontsize=7)
        fig.savefig(out / "preview.png", dpi=100, bbox_inches="tight")
    except ImportError:
        pass
    print("wrote", out)


if __name__ == "__main__":
    main()
