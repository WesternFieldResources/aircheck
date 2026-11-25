"""Run bandcheck on every pixel of an AVIRIS reflectance cube and save the ranked lists.

This is the expensive pass: ~1 ms/pixel/core with the default batch engine
(bandcheck.batch), ~0.15 s/pixel/core with --engine scalar (engine.analyze per pixel). It stores, per pixel, the top-K
ranked options (identity code + fit) so blend maps can be rebuilt cheaply with
aircheck/fingerprint.py etc. as often as you like.

    python aircheck/rank.py CUBE.hdr OUTDIR [--workers 22] [--k 12] [--floor .30]
        [--rows 0:7072] [--cols 0:817] [--step 1]

Output (resumable: finished row-chunks are skipped on restart):
    OUTDIR/chunks/rows_<a>_<b>.npz   ids (r,c,K) int16, scores (r,c,K) float16
    OUTDIR/vocab.json                identity code -> {id,label,level,components}
    OUTDIR/meta.json                 cube geometry + run settings
Code -1 = empty slot, -2 = nodata pixel.
"""
import argparse, json, os, re, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

if os.environ.get("BANDCHECK_SRC"):                  # optional: use a bandcheck checkout instead of the installed package
    sys.path.insert(0, os.environ["BANDCHECK_SRC"])


def read_envi_header(path):
    text = Path(path).read_text()
    hdr = {}
    for m in re.finditer(r"^\s*([\w ]+?)\s*=\s*(\{.*?\}|[^\n]*)", text, re.M | re.S):
        hdr[m.group(1).strip().lower()] = m.group(2).strip()
    def arr(key):
        return np.array([float(v) for v in hdr[key].strip("{}").split(",")]) if key in hdr else None
    return hdr, arr


def open_cube(hdr_path):
    hdr, arr = read_envi_header(hdr_path)
    lines, samples, bands = int(hdr["lines"]), int(hdr["samples"]), int(hdr["bands"])
    dtype = {"4": "<f4", "2": "<i2", "12": "<u2", "5": "<f8"}[hdr["data type"]]
    if hdr.get("byte order", "0") == "1":
        dtype = ">" + dtype[1:]
    img = Path(hdr_path).with_suffix("") if Path(hdr_path).suffix == ".hdr" else Path(hdr_path)
    if not img.exists():
        img = Path(str(hdr_path)[:-4])
    for ext in (".bin", ".img", ".dat"):          # ENVI data files often carry an extension
        if not img.exists():
            img = Path(str(hdr_path)[:-4] + ext)
    il = hdr.get("interleave", "bil").lower()
    shape = {"bil": (lines, bands, samples), "bip": (lines, samples, bands), "bsq": (bands, lines, samples)}[il]
    mm = np.memmap(img, dtype=dtype, mode="r", offset=int(hdr.get("header offset", 0)), shape=shape)
    wl = arr("wavelength")
    if "nanomet" in hdr.get("wavelength units", "").lower() or wl.max() > 100:
        wl = wl / 1000.0
    bbl = arr("bbl")
    return mm, il, wl, (bbl if bbl is not None else np.ones(bands)), hdr, (lines, samples, bands)


def pixel_rows(mm, il, r0, r1):
    if il == "bil":
        return np.asarray(mm[r0:r1]).transpose(0, 2, 1)   # (r, c, b)
    if il == "bip":
        return np.asarray(mm[r0:r1])
    return np.asarray(mm[:, r0:r1]).transpose(1, 2, 0)


# ---------------------------------------------------------------- worker
_G = {}

def _init(hdr_path, k, floor, engine="batch"):
    _low_priority()
    from bandcheck.engine import analyze
    mm, il, wl, bbl, _, _ = open_cube(hdr_path)
    # AVIRIS has overlapping detector wavelengths; keep a strictly increasing subset.
    order = np.argsort(wl, kind="stable")
    keep, last = [], -1.0
    for i in order:
        if bbl[i] > 0 and wl[i] > last:
            keep.append(i); last = wl[i]
    _G.update(analyze=analyze, mm=mm, il=il, wl=wl[keep], keep=np.array(keep), k=k,
              policy={"reporting_floor": floor}, vocab={}, batch=None)
    if engine == "batch":
        # Same results as analyze() (checked to ~1e-13 on fits, identical rankings),
        # evaluated for a whole chunk at once.
        from bandcheck.batch import BatchEngine
        _G["batch"] = BatchEngine(_G["wl"], floor)


def _classify(spec):
    res, _ = _G["analyze"](_G["wl"], spec, _G["policy"])
    opts = [(o["id"], o["label"], o["level"], o.get("components") or [], float(o["score"]))
            for o in res["ranked_options"]]
    info = res.get("information") or {}
    extra = [(f["id"], f["label"], "family", f.get("components") or [], float(f["score"]))
             for f in info.get("families") or []]
    extra += [("sig:" + g["case"], g["label"], "signature", [], float(g["score"]))
              for g in info.get("signatures") or []]
    extra.sort(key=lambda t: -t[4])
    return opts, extra


def _work(args):
    r0, r1, cols, step, outfile, scale = args
    block = pixel_rows(_G["mm"], _G["il"], r0, r1)[::step, cols[0]:cols[1]:step][:, :, _G["keep"]]
    block = block.astype(np.float64) * scale
    R, C, K = block.shape[0], block.shape[1], _G["k"]
    ids = np.full((R, C, K), -1, np.int16)
    scores = np.zeros((R, C, K), np.float16)
    xids = np.full((R, C, K), -1, np.int16)
    xscores = np.zeros((R, C, K), np.float16)
    nopt = np.zeros((R, C), np.int16)
    bright = np.full((R, C), np.nan, np.float32)
    names = {}
    flat = block.reshape(R * C, -1)
    good = np.isfinite(flat) & (flat > -1) & (flat < 5)
    with np.errstate(invalid="ignore"):
        ok = (good.sum(1) >= 0.8 * flat.shape[1]) & (np.nanmax(np.abs(flat), 1) > 0)
    clean = np.where(good, np.clip(flat, 0, None), np.nan)
    eng, out, pos = _G["batch"], None, {}
    if eng is not None and ok.any():
        idx = np.flatnonzero(ok)
        out = eng.run(clean[idx])
        pos = {p: n for n, p in enumerate(idx)}
    for i in range(R):
        for j in range(C):
            p = i * C + j
            if not ok[p]:
                ids[i, j, :] = -2
                continue
            s = clean[p]
            bright[i, j] = np.nanmean(s)
            try:
                if out is not None:
                    if not out["usable"][pos[p]]:
                        raise ValueError("fewer than 8 usable points")
                    opts, extra = eng.ranked(out, pos[p])
                else:
                    opts, extra = _classify(s)
            except Exception:
                ids[i, j, :] = -2
                continue
            nopt[i, j] = len(opts)
            for arr_i, arr_s, lst in ((ids, scores, opts), (xids, xscores, extra)):
                for n, (oid, label, level, comps, sc) in enumerate(lst[:K]):
                    names.setdefault(oid, (label, level, comps))
                    arr_i[i, j, n] = hash_slot(names, oid)
                    arr_s[i, j, n] = sc
    np.savez_compressed(outfile, ids=ids, scores=scores, xids=xids, xscores=xscores,
                        n_options=nopt, brightness=bright,
                        local_names=json.dumps([[oid, *names[oid]] for oid in names]))
    return outfile


def hash_slot(names, oid):
    # Local (per-chunk) code = insertion index; remapped to the global vocab later.
    return list(names).index(oid)
# Saved per chunk: ids/scores = ranked_options at or above --floor (common.FLOOR by default; older runs used 0
# reports, truncated at K; n_options records the untruncated count), xids/xscores =
# family + generic signature evidence from `information`, brightness = mean reflectance.


# ---------------------------------------------------------------- driver
def _low_priority():
    """Below-normal priority on Windows (inherited by pool workers) so the desktop stays usable."""
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    except Exception:
        try: os.nice(10)
        except Exception: pass


def main(argv=None):
    _low_priority()
    p = argparse.ArgumentParser()
    p.add_argument("hdr"); p.add_argument("out")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--k", type=int, default=48)
    p.add_argument("--floor", type=float, default=None, help="fit cutoff; options below it are not stored (default common.FLOOR)")
    p.add_argument("--rows", default=None); p.add_argument("--cols", default=None)
    p.add_argument("--step", type=int, default=1, help="pixel stride for quick previews")
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--first", default=None, help="row range a:b to process before the rest")
    p.add_argument("--scale", type=float, default=None, help="reflectance multiplier (auto)")
    p.add_argument("--engine", choices=["batch", "scalar"], default="batch",
                   help="batch = bandcheck.batch (fast); scalar = engine.analyze per pixel")
    a = p.parse_args(argv)
    if a.floor is None:
        from common import FLOOR
        a.floor = FLOOR

    mm, il, wl, bbl, hdr, (L, S, B) = open_cube(a.hdr)
    rows = [int(x) for x in a.rows.split(":")] if a.rows else [0, L]
    cols = [int(x) for x in a.cols.split(":")] if a.cols else [0, S]
    scale = a.scale
    if scale is None:   # sniff: integer-scaled (x10000) vs fractional reflectance
        mid = pixel_rows(mm, il, L // 2, L // 2 + 1)[0]
        v = mid[np.isfinite(mid) & (mid > 0)]
        scale = 1e-4 if v.size and np.median(v) > 50 else 1.0
    out = Path(a.out); (out / "chunks").mkdir(parents=True, exist_ok=True)
    step = a.step
    meta = dict(hdr=str(Path(a.hdr).resolve()), rows=rows, cols=cols, step=step, k=a.k,
                floor=a.floor, scale=scale, lines=L, samples=S,
                map_info=hdr.get("map info"), coordinate_system=hdr.get("coordinate system string"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    span = a.chunk * step
    jobs = []
    for r0 in range(rows[0], rows[1], span):
        r1 = min(r0 + span, rows[1])
        f = out / "chunks" / f"rows_{r0:05d}_{r1:05d}.npz"
        if not f.exists():
            jobs.append((r0, r1, cols, step, str(f), scale))
    if a.first:
        fa, fb = (int(x) for x in a.first.split(":"))
        jobs.sort(key=lambda j: not (j[0] < fb and j[1] > fa))
    total = len(jobs)
    print(f"{total} chunks to do, {a.workers} workers, scale={scale}", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.hdr, a.k, a.floor, a.engine)) as pool:
        for n, f in enumerate(pool.imap_unordered(_work, jobs), 1):
            el = time.time() - t0
            print(f"[{n}/{total}] {Path(f).name}  elapsed {el/60:.1f} min  eta {el/n*(total-n)/60:.1f} min", flush=True)
    print("done")


if __name__ == "__main__":
    main()
