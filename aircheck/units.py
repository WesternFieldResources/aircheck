"""Unsupervised units + multi-scale novelty from mineral-evidence fingerprints.

    python aircheck/units.py RUNDIR [--fp fingerprint] [--cell 5] [--compactness .15]
        [--levels 4] [--k auto] [--smooth 30] [--zthr 3]

Pipeline
  1. SLIC superpixels on sqrt(family evidence) (k-means in fingerprint + x,y space; Voronoi-like
     cells whose edges follow mineral boundaries). Pixels with no bandcheck option are excluded
     and reported as their own "no match" layer.
  2. Hierarchical merge of adjacent cells (spatially constrained Ward). Every merge is recorded,
     so units exist at every scale. Each unit gets birth/death merge heights; lifetime =
     log(death/birth) = how long it resists being absorbed, independent of its size.
  3. Unit novelty vs its adjacent units at each saved level: weighted Jaccard, cosine and
     Jensen-Shannon distances, plus a significance z = separation / internal noise
     (effective n = number of cells, to respect spatial autocorrelation).
  4. Pixel novelty vs its own cell (robust z), for 1-pixel oddities SLIC absorbed;
     brightness z is reported so pure albedo/shadow departures can be discounted.
  5. Global k-means on cell fingerprints -> scene-wide blend types (base map colours).
  6. Smoothed family evidence for regional trends (question 1).

Writes RUNDIR/units[_TAG]/: units.gpkg (cells, units_L1..Ln, anomalies, pixel_anomalies),
blend_type.tif, cells.tif, units.tif, unit_novelty.tif, pixel_novelty.tif, family_smooth.tif,
blend_types.csv, anomalies.csv, preview.png
"""
import argparse, colorsys, csv, heapq, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import transform_crs, write_tif

EPS = 1e-6


# ---------------------------------------------------------------- distances (raw evidence)
def d_wjaccard(a, b):
    den = np.maximum(a, b).sum(-1)
    return np.where(den > EPS, 1 - np.minimum(a, b).sum(-1) / np.maximum(den, EPS), 0.0)

def d_cosine(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    ok = (na > EPS) & (nb > EPS)
    return np.where(ok, 1 - (a * b).sum(-1) / np.maximum(na * nb, EPS), np.where((na > EPS) | (nb > EPS), 1.0, 0.0))

def d_js(a, b):
    p = a + EPS; q = b + EPS
    p = p / p.sum(-1, keepdims=True); q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)
    js = 0.5 * (p * np.log2(p / m)).sum(-1) + 0.5 * (q * np.log2(q / m)).sum(-1)
    return np.sqrt(np.clip(js, 0, 1))


# ---------------------------------------------------------------- cells
class Stats:
    """Additive per-region sums: n, sum x, sum x^2 (feature space), coordinate moments."""
    def __init__(self, n, s1, s2, raw1, xy):
        self.n, self.s1, self.s2, self.raw1, self.xy = n, s1, s2, raw1, xy   # xy = [sx, sy, sxx, syy, sxy]
    def __add__(self, o):
        return Stats(self.n + o.n, self.s1 + o.s1, self.s2 + o.s2, self.raw1 + o.raw1, self.xy + o.xy)
    @property
    def mean(self): return self.s1 / self.n
    @property
    def raw_mean(self): return self.raw1 / self.n
    @property
    def var(self): return max(0.0, float((self.s2 / self.n - self.mean ** 2).sum()))
    def shape(self):
        sx, sy, sxx, syy, sxy = self.xy / self.n
        c = np.array([[sxx - sx * sx, sxy - sx * sy], [sxy - sx * sy, syy - sy * sy]])
        ev = np.sort(np.linalg.eigvalsh(c))[::-1]
        return float(np.sqrt((ev[0] + 0.25) / (ev[1] + 0.25)))   # elongation, +.25 = pixel extent


def cell_stats(labels, X, R):
    """X = sqrt evidence (used for structure), R = raw evidence (used for reporting/metrics)."""
    L = labels.max()
    idx = np.arange(1, L + 1)
    yy, xx = np.indices(labels.shape)
    lab = labels.ravel(); m = lab > 0; lab = lab[m]
    n = np.bincount(lab, minlength=L + 1)[1:].astype(float)
    def bsum(v): return np.bincount(lab, weights=v[m], minlength=L + 1)[1:]
    F = X.shape[-1]
    Xf = X.reshape(-1, F); Rf = R.reshape(-1, F)
    s1 = np.stack([bsum(Xf[:, f]) for f in range(F)], 1)
    s2 = np.stack([bsum(Xf[:, f] ** 2) for f in range(F)], 1)
    r1 = np.stack([bsum(Rf[:, f]) for f in range(F)], 1)
    x, y = xx.ravel().astype(float), yy.ravel().astype(float)
    xy = np.stack([bsum(x), bsum(y), bsum(x * x), bsum(y * y), bsum(x * y)], 1)
    return [Stats(n[i], s1[i], s2[i], r1[i], xy[i]) for i in range(L)], idx


def adjacency(labels):
    pairs = set()
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        m = (a != b) & (a > 0) & (b > 0)
        for u, v in zip(a[m].tolist(), b[m].tolist()):
            pairs.add((u, v) if u < v else (v, u))
    return pairs


# ---------------------------------------------------------------- hierarchy
def ward(sa, sb):
    return sa.n * sb.n / (sa.n + sb.n) * float(((sa.mean - sb.mean) ** 2).sum())


def build_tree(stats, pairs):
    """Spatially constrained Ward merging. Node ids: cells 0..C-1, merges C... Returns merges list."""
    C = len(stats)
    nodes = list(stats); alive = [True] * C; birth = [0.0] * C
    nbrs = [set() for _ in range(C)]
    for u, v in pairs:
        nbrs[u - 1].add(v - 1); nbrs[v - 1].add(u - 1)
    heap = [(ward(nodes[a], nodes[b]), a, b) for a in range(C) for b in nbrs[a] if a < b]
    heapq.heapify(heap)
    merges, death, parent = [], {}, {}
    while heap:
        h, a, b = heapq.heappop(heap)
        if not (alive[a] and alive[b]):
            continue
        c = len(nodes)
        nodes.append(nodes[a] + nodes[b]); alive.append(True); birth.append(h)
        alive[a] = alive[b] = False
        death[a] = death[b] = h; parent[a] = parent[b] = c
        nb = (nbrs[a] | nbrs[b]) - {a, b}
        nbrs.append(nb)
        for x in nb:
            nbrs[x].discard(a); nbrs[x].discard(b); nbrs[x].add(c)
            heapq.heappush(heap, (ward(nodes[c], nodes[x]), min(c, x), max(c, x)))
        merges.append((a, b, c, h))
    return nodes, birth, death, parent, merges


def cut(C, merges, n_units):
    """Cell -> unit node id after merging until n_units components remain (per connected piece)."""
    parent = list(range(C + len(merges)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for a, b, c, h in merges[: max(0, C - n_units)]:
        parent[a] = c; parent[b] = c
    return np.array([find(i) for i in range(C)])


# ---------------------------------------------------------------- helpers
def palette(n):
    g = 0.61803398875
    return [tuple(int(255 * c) for c in colorsys.hsv_to_rgb((i * g) % 1, .55 + .35 * (i % 2), .95 - .3 * ((i // 2) % 2))) for i in range(n)]


def drivers(diff, names, thr=0.08, top=3):
    o = np.argsort(-np.abs(diff))[:top]
    return ", ".join(f"{'+' if diff[i] > 0 else '-'}{names[i]} {abs(diff[i]):.2f}" for i in o if abs(diff[i]) >= thr)


def polygons(label_img, transform, ids=None):
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union
    out = {}
    for geom, v in shapes(label_img.astype(np.int32), mask=label_img > 0, transform=transform):
        out.setdefault(int(v), []).append(shape(geom))
    return {k: unary_union(g) for k, g in out.items() if ids is None or k in ids}


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--fp", default="fingerprint", help="fingerprint folder name inside RUNDIR")
    ap.add_argument("--cell", type=float, default=5, help="nominal SLIC cell size, px")
    ap.add_argument("--compactness", type=float, default=0.15)
    ap.add_argument("--levels", type=int, default=4, help="number of saved hierarchy levels (each 4x fewer units)")
    ap.add_argument("--k", default="auto", help="global blend types (int or auto)")
    ap.add_argument("--smooth", type=float, default=30, help="gaussian sigma (px) for regional trend maps")
    ap.add_argument("--zthr", type=float, default=3.0, help="unit significance gate")
    ap.add_argument("--ethr", type=float, default=1.5, help="unit effect size for the anomalies layer")
    ap.add_argument("--pix-z", type=float, default=4.0)
    ap.add_argument("--pix-d", type=float, default=0.25)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    run = Path(a.run)
    meta = json.loads((run / "meta.json").read_text())
    fp = np.load(run / a.fp / "fingerprint.npz")
    R = fp["family"].astype(np.float32); names = [str(x) for x in fp["family_names"]]
    valid, empty, bright = fp["valid"], fp["empty"], fp["brightness"]
    H, W, F = R.shape
    X = np.sqrt(np.clip(R, 0, 1))                       # Hellinger-like: tames dominant families
    use = valid & ~empty
    out = run / ("units" + (f"_{a.tag}" if a.tag else "")); out.mkdir(exist_ok=True)
    T, crs = transform_crs(meta)
    px_area = abs(T.a * T.e - T.b * T.d)

    # 1. SLIC -------------------------------------------------------------
    from skimage.segmentation import slic
    n_seg = max(2, int(use.sum() / a.cell ** 2))
    cells = slic(np.where(use[..., None], X, 0), n_segments=n_seg, compactness=a.compactness,
                 channel_axis=-1, mask=use, start_label=1, convert2lab=False, enforce_connectivity=True)
    cells = cells.astype(np.int32)
    # relabel compactly
    u, inv = np.unique(cells, return_inverse=True)
    cells = inv.reshape(cells.shape).astype(np.int32) if u[0] == 0 else (inv + 1).reshape(cells.shape).astype(np.int32)
    C = cells.max()
    stats, _ = cell_stats(cells, X, R)
    pairs = adjacency(cells)
    print(f"{use.sum()} px -> {C} cells, {len(pairs)} adjacencies")

    # 2. hierarchy --------------------------------------------------------
    nodes, birth, death, parent, merges = build_tree(stats, pairs)
    top_h = max([m[3] for m in merges] + [1.0])
    life = lambda i: float(np.log((death.get(i, top_h * 2) + EPS) / (birth[i] + EPS))) if birth[i] > 0 else float(np.log((death.get(i, top_h * 2) + EPS) / EPS))
    level_sizes = [C] + [max(2, C // 4 ** l) for l in range(1, a.levels + 1)]

    # 5. global blend types (cells) --------------------------------------
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    cm = np.array([s.mean for s in stats]); cw = np.array([s.n for s in stats])
    ks = [int(a.k)] if a.k != "auto" else list(range(6, 17, 2))
    best = None
    rng = np.random.default_rng(0)
    samp = rng.choice(C, min(C, 4000), replace=False)
    for k in ks:
        if k >= C:
            continue
        km = KMeans(k, n_init=4, random_state=0).fit(cm, sample_weight=cw)
        sc = silhouette_score(cm[samp], km.labels_[samp]) if len(ks) > 1 else 0
        if best is None or sc > best[0]:
            best = (sc, k, km)
    _, K, km = best
    cell_type = km.labels_ + 1
    btype = np.zeros((H, W), np.uint8); btype[cells > 0] = cell_type[cells[cells > 0] - 1]
    cent_raw = np.array([np.average([stats[i].raw_mean for i in np.nonzero(km.labels_ == t)[0]], 0,
                                    weights=cw[km.labels_ == t]) for t in range(K)])
    tcols = palette(K)
    with open(out / "blend_types.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["type", "share", "r", "g", "b"] + names)
        for t in range(K):
            w.writerow([t + 1, round(float(cw[km.labels_ == t].sum() / cw.sum()), 4), *tcols[t]] + [round(float(x), 3) for x in cent_raw[t]])
    type_names = []
    for t in range(K):
        o = np.argsort(-cent_raw[t])[:3]
        type_names.append(" > ".join(f"{names[i]}" for i in o if cent_raw[t][i] > 0.05) or "weak")
    print(f"{K} blend types:")
    for t in range(K):
        print(f"  {t+1:2d}  {cw[km.labels_ == t].sum() / cw.sum():6.1%}  {type_names[t]}")

    # 3. unit novelty at each level --------------------------------------
    unit_rows, level_maps = [], []
    nov_px = np.zeros((H, W), np.float32)        # max z over levels per pixel
    for li, size in enumerate(level_sizes):
        node_of_cell = cut(C, merges, size) if li else np.arange(C)
        uniq, ucell = np.unique(node_of_cell, return_inverse=True)
        umap = np.zeros((H, W), np.int32); umap[cells > 0] = ucell[cells[cells > 0] - 1] + 1
        level_maps.append(umap)
        U = len(uniq)
        ust = [None] * U; ncell = np.zeros(U, int)
        for ci, ui in enumerate(ucell):
            ust[ui] = stats[ci] if ust[ui] is None else ust[ui] + stats[ci]; ncell[ui] += 1
        unbr = [set() for _ in range(U)]
        for p, q in pairs:
            x, y = ucell[p - 1], ucell[q - 1]
            if x != y:
                unbr[x].add(y); unbr[y].add(x)
        tv = np.zeros((U, K + 1)); np.add.at(tv, (ucell, cell_type), cw)
        utype = tv.argmax(1)
        zs = np.zeros(U); es = np.zeros(U)
        for ui in range(U):
            s = ust[ui]
            if not unbr[ui]:
                continue
            nb = None; nbc = 0
            for v in unbr[ui]:
                nb = ust[v] if nb is None else nb + ust[v]; nbc += ncell[v]
            sep = float(np.sqrt(((s.mean - nb.mean) ** 2).sum()))
            noise = np.sqrt(s.var / max(1, ncell[ui]) + nb.var / max(1, nbc) + 0.02 ** 2)
            z = sep / noise; zs[ui] = z
            # effect size: separation in units of within-region spread (size-independent)
            eff = sep / np.sqrt(0.5 * (s.var + nb.var) + 0.02 ** 2); es[ui] = eff
            ra, rb = s.raw_mean, nb.raw_mean
            node = int(uniq[ui])
            unit_rows.append(dict(level=li, unit=ui + 1, node=node, n_px=int(s.n), n_cells=int(ncell[ui]),
                                  area_m2=round(s.n * px_area), elongation=round(s.shape(), 2),
                                  lifetime=round(life(node), 3), z=round(z, 2), effect=round(float(eff), 2),
                                  d_wjaccard=round(float(d_wjaccard(ra, rb)), 3),
                                  d_cosine=round(float(d_cosine(ra, rb)), 3),
                                  d_js=round(float(d_js(ra, rb)), 3),
                                  drivers=drivers(ra - rb, names),
                                  top=", ".join(f"{names[i]} {ra[i]:.2f}" for i in np.argsort(-ra)[:4] if ra[i] > 0.05),
                                  blend_type=int(utype[ui])))
        emap = np.zeros((H, W), np.float32)
        sig = (zs >= a.zthr)
        emap[umap > 0] = np.where(sig, es, 0)[umap[umap > 0] - 1]
        # novelty map: largest significant effect over intermediate levels (top level = scene halves)
        if 0 < li < len(level_sizes) - 1 or len(level_sizes) <= 2:
            nov_px = np.maximum(nov_px, emap)
        print(f"  level {li}: {U} units, max z {zs.max():.1f}, max effect {es.max():.2f}, significant {sig.sum()}")

    # 4. pixel vs its cell ----------------------------------------------
    cmx = np.array([s.mean for s in stats])
    d = np.zeros((H, W), np.float32)
    m = cells > 0
    d[m] = np.sqrt(((X[m] - cmx[cells[m] - 1]) ** 2).sum(-1))
    idx = np.arange(1, C + 1)
    med = np.array(ndimage.median(d, cells, idx)); mad = np.array(ndimage.median(np.abs(d - med[np.maximum(cells, 1) - 1]), cells, idx))
    pz = np.zeros((H, W), np.float32)
    pz[m] = (d[m] - med[cells[m] - 1]) / (1.4826 * mad[cells[m] - 1] + 0.02)
    bmed = np.array(ndimage.median(np.nan_to_num(bright), cells, idx))
    bmad = np.array(ndimage.median(np.abs(np.nan_to_num(bright) - bmed[np.maximum(cells, 1) - 1]), cells, idx))
    bz = np.zeros((H, W), np.float32)
    bz[m] = (bright[m] - bmed[cells[m] - 1]) / (1.4826 * bmad[cells[m] - 1] + 1e-3)
    flag = m & (pz >= a.pix_z) & (d >= a.pix_d)
    pclus, npc = ndimage.label(flag, structure=np.ones((3, 3)))
    pix_rows = []
    for k in range(1, npc + 1):
        mm = pclus == k
        rp = R[mm].mean(0)
        cmr = np.array([stats[c - 1].raw_mean for c in cells[mm]]).mean(0)
        pix_rows.append(dict(id=k, n_px=int(mm.sum()), max_z=round(float(pz[mm].max()), 1),
                             d_cosine=round(float(d_cosine(rp, cmr)), 3), bright_z=round(float(bz[mm].mean()), 1),
                             drivers=drivers(rp - cmr, names),
                             top=", ".join(f"{names[i]} {rp[i]:.2f}" for i in np.argsort(-rp)[:4] if rp[i] > 0.05)))

    # 6. regional trends -------------------------------------------------
    wts = ndimage.gaussian_filter(use.astype(np.float32), a.smooth)
    sm = np.stack([ndimage.gaussian_filter(np.where(use, R[..., f], 0), a.smooth) for f in range(F)], 0) / np.maximum(wts, 1e-3)
    sm[:, ~valid] = np.nan

    # ---- write rasters
    write_tif(out / "cells.tif", cells, meta, nodata=0)
    write_tif(out / "units.tif", np.stack(level_maps[1:] or level_maps), meta, nodata=0,
              band_names=[f"L{i}" for i in range(1, len(level_maps))] or ["L0"])
    write_tif(out / "blend_type.tif", btype, meta, nodata=0)
    write_tif(out / "unit_novelty.tif", np.where(use, nov_px, np.nan).astype(np.float32), meta, nodata=np.nan)
    write_tif(out / "pixel_novelty.tif", np.stack([np.where(m, d, np.nan), np.where(m, pz, np.nan), np.where(m, bz, np.nan),
                                                   flag.astype(np.float32)]).astype(np.float32), meta, nodata=np.nan,
              band_names=["distance_to_cell", "robust_z", "brightness_z", "flag"])
    write_tif(out / "family_smooth.tif", sm.astype(np.float32), meta, nodata=np.nan, band_names=names)
    write_tif(out / "no_match.tif", (valid & empty).astype(np.uint8), meta, nodata=None)

    # ---- polygons
    import geopandas as gpd
    gpkg = out / "units.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    for li, umap in enumerate(level_maps):
        rows = [r for r in unit_rows if r["level"] == li]
        polys = polygons(umap, T)
        g = gpd.GeoDataFrame([dict(r, blend_name=type_names[r["blend_type"] - 1]) for r in rows],
                             geometry=[polys.get(r["unit"]) for r in rows], crs=crs)
        g.to_file(gpkg, layer="cells" if li == 0 else f"units_L{li}", driver="GPKG")
    anomalies = sorted([r for r in unit_rows if r["level"] > 0 and r["z"] >= a.zthr and r["effect"] >= a.ethr],
                       key=lambda r: -r["effect"])
    if anomalies:
        geoms = []
        for r in anomalies:
            geoms.append(polygons(level_maps[r["level"]], T, {r["unit"]}).get(r["unit"]))
        gpd.GeoDataFrame(anomalies, geometry=geoms, crs=crs).to_file(gpkg, layer="anomalies", driver="GPKG")
    if pix_rows:
        pp = polygons(pclus, T)
        gpd.GeoDataFrame(pix_rows, geometry=[pp.get(r["id"]) for r in pix_rows], crs=crs).to_file(gpkg, layer="pixel_anomalies", driver="GPKG")
    with open(out / "anomalies.csv", "w", newline="") as f:
        if anomalies:
            w = csv.DictWriter(f, fieldnames=list(anomalies[0])); w.writeheader(); w.writerows(anomalies)
    (out / "settings.json").write_text(json.dumps(dict(vars(a), cells=int(C), blend_types=K, type_names=type_names), indent=1))

    # ---- preview
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        from skimage.segmentation import find_boundaries
        lut = np.array([(0, 0, 0)] + tcols, np.uint8)
        base = lut[btype].copy(); base[valid & empty] = (225, 225, 235)
        L2 = level_maps[min(2, len(level_maps) - 1)]
        withb = base.copy(); withb[find_boundaries(L2, mode="inner") & (L2 > 0)] = (0, 0, 0)
        fig, ax = plt.subplots(1, 4, figsize=(18, 12))
        ax[0].imshow(base, interpolation="nearest"); ax[0].set_title(f"blend types (k={K})")
        ax[1].imshow(withb, interpolation="nearest"); ax[1].set_title(f"units, level {min(2, len(level_maps)-1)}")
        im = ax[2].imshow(np.where(use, nov_px, np.nan), cmap="magma", vmin=0, vmax=4, interpolation="nearest"); ax[2].set_title("unit novelty (effect size, significant only)")
        fig.colorbar(im, ax=ax[2], shrink=.3)
        ax[3].imshow(base // 3 + 120, interpolation="nearest"); yy, xx = np.nonzero(flag); ax[3].scatter(xx, yy, s=4, c="red"); ax[3].set_title(f"pixel anomalies ({npc})")
        for x in ax: x.set_xticks([]); x.set_yticks([])
        fig.savefig(out / "preview.png", dpi=100, bbox_inches="tight")
    except ImportError:
        pass
    print(f"{len(anomalies)} unit anomalies (z>={a.zthr}, effect>={a.ethr}), {npc} pixel-anomaly clusters")
    for r in anomalies[:10]:
        print(f"  L{r['level']} eff={r['effect']:4.1f} z={r['z']:5.1f} {r['area_m2']/1e4:8.1f} ha elong {r['elongation']:4.1f}  {r['drivers']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
