"""Shared helpers for the AVIRIS tools: load saved rankings, georeference outputs."""
import glob, json
from pathlib import Path
import numpy as np

# One evidence cutoff for every stage (rank, fingerprint, signals): a rule result below this fit
# is no data. Clusters and maps leave such pixels empty (transparent).
FLOOR = 0.30

def edge_distance(swath):
    """Per pixel, columns to the swath's left and right edge in its own row (flight lines run
    up the raster, so these are the cross-track edges). Outside the swath: -1."""
    H, W = swath.shape
    cols = np.arange(W)[None, :]
    has = swath.any(1)
    first = np.where(has, swath.argmax(1), 0)[:, None]
    last = np.where(has, W - 1 - swath[:, ::-1].argmax(1), -1)[:, None]
    return np.where(swath, cols - first, -1), np.where(swath, last - cols, -1)


def edge_ribbons(lit, swath, band=20, ratio=5.0):
    """Surgical edge clean-up for one signal: on each side (left/right), if the signal lights the
    first `band` columns far more often than the interior (a thin edge-parallel ribbon: bad
    edge spectra, not geology), return how many columns to blank on that side; else 0.
    Every other pixel, and every other signal, is left alone."""
    out = {}
    for side, d in zip(("left", "right"), edge_distance(swath)):
        interior = lit[d >= 2 * band].mean() if (d >= 2 * band).any() else 0.0
        rate = np.array([lit[d == k].mean() if (d == k).any() else 0.0 for k in range(band)])
        if rate.max() <= ratio * interior + 0.002:
            out[side] = 0
            continue
        peak = int(rate.argmax())
        after = np.nonzero(rate[peak:] <= 2 * interior + 0.001)[0]
        out[side] = peak + int(after[0]) if after.size else band
    return out


def product(run, label, ext=".tif"):
    """Identifiable output name: <area>_<flight line>_<label>.tif, e.g. cuprite_ang20140625t191627_family24.tif.
    RUN is <areas>/<area>/_work/<flight line>; the files stay in their product folders."""
    run = Path(run).resolve()
    area = run.parent.parent if run.parent.name == "_work" else run.parent   # areas/<area>/_work/<flight>
    return f"{area.name}_{run.name}_{label}{ext}"


def load_run(run):
    """Assemble chunk files into full arrays with one global vocabulary.

    Returns meta, dict(ids, scores, xids, xscores, n_options, brightness), vocab.
    Codes: >=0 vocab index, -1 empty slot, -2 nodata pixel, -3 not yet ranked.
    """
    run = Path(run)
    meta = json.loads((run / "meta.json").read_text())
    step = meta["step"]; r0, r1 = meta["rows"]; c0, c1 = meta["cols"]
    H = len(range(r0, r1, step)); W = len(range(c0, c1, step)); K = meta["k"]
    A = dict(ids=np.full((H, W, K), -3, np.int32), scores=np.zeros((H, W, K), np.float32),
             xids=np.full((H, W, K), -1, np.int32), xscores=np.zeros((H, W, K), np.float32),
             n_options=np.zeros((H, W), np.int16), brightness=np.full((H, W), np.nan, np.float32))
    vocab, index = [], {}
    for f in sorted(glob.glob(str(run / "chunks" / "*.npz"))):
        a = int(Path(f).stem.split("_")[1])
        d = np.load(f)
        remap = []
        for oid, label, level, comps in json.loads(str(d["local_names"])):
            if oid not in index:
                index[oid] = len(vocab); vocab.append(dict(id=oid, label=label, level=level, components=comps))
            remap.append(index[oid])
        remap = np.array(remap + [0], np.int32)
        i0 = (a - r0) // step
        for key in ("ids", "xids"):
            if key in d.files:
                li = d[key].astype(np.int32)
                g = np.where(li >= 0, remap[np.clip(li, 0, None)], li)
                A[key][i0:i0 + g.shape[0], :, :g.shape[2]] = g
        for key in ("scores", "xscores"):
            if key in d.files:
                A[key][i0:i0 + d[key].shape[0], :, :d[key].shape[2]] = d[key]
        for key in ("n_options", "brightness"):
            if key in d.files:
                A[key][i0:i0 + d[key].shape[0]] = d[key]
    return meta, A, vocab


def transform_crs(meta):
    """Affine transform + CRS for output pixel grid, read via GDAL from the source cube."""
    import rasterio
    from rasterio.transform import Affine
    from pathlib import Path
    img = meta["hdr"][:-4] if meta["hdr"].endswith(".hdr") else meta["hdr"]
    for ext in (".bin", ".img", ".dat"):          # ENVI data files often carry an extension
        if not Path(img).exists() and Path(img + ext).exists():
            img = img + ext
    with rasterio.open(img) as src:
        t, crs = src.transform, src.crs
    return t * Affine.translation(meta["cols"][0], meta["rows"][0]) * Affine.scale(meta["step"]), crs


def write_tif(path, arr, meta, nodata=None, band_names=None):
    import rasterio
    arr = arr if arr.ndim == 3 else arr[None]          # (bands, H, W)
    t, crs = transform_crs(meta)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=arr.dtype, crs=crs, transform=t, nodata=nodata, compress="deflate") as dst:
        dst.write(arr)
        for i, n in enumerate(band_names or []):
            dst.set_band_description(i + 1, n)


def low_priority():
    """Below-normal priority on Windows (inherited by child processes) so the desktop stays usable."""
    import os
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    except Exception:
        try: os.nice(10)
        except Exception: pass
