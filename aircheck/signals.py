"""Phase 3: geologically significant signals (gold-making action) as an excitement heat map.

Pure re-reading of saved rankings: no classification; nothing in RUNDIR is modified except
the new output folder.

    python aircheck/signals.py RUNDIR [--signals aircheck/config/signals.json] [--floor .30]
        [--rel .55] [--decay .05] [--support .34] [--tag NAME]

Per option at rank r (0-based) with fit q, top-ranked fit q1:
    e = q * clip((q/q1 - rel) / (1 - rel), 0, 1) * exp(-decay * r)   if q >= floor
So a mineral at rank 9 that fits nearly as well as the winner still lights up; a weak tail
fit does not. A mixture credits a signal mineral only by its lead over its twins (the
same mixture without that mineral, or with it swapped out), so a mineral riding on its
partner's fit does not light up.
Signals with anomaly_pct keep only values above that percentile of their own
non-zero scene values (for assemblages common in the background).
Shadow penalty: evidence is faded on dim pixels and sharp brightness edges (see
shadow_weight), which otherwise produce false pyrophyllite/NH4 fits at slope breaks.
Spatial coherence: evidence is multiplied by the share of the 8 neighbours that also show it,
scaled so --support of them gives full credit (isolated speckle fades).

Writes RUNDIR/signals[_TAG]/:
    <area>_<flight>_<signal>.tif      one per signal, float evidence, NaN nodata; publish.py turns these
                                      into the styled polygon layers of <area>_signals.gpkg
    <area>_<flight>_signals.json      lit/strong percentages per signal + the settings used
--previews adds legend.png, heat.png, signal_<name>.png and signals.npz.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_run, write_tif, product, FLOOR, edge_distance, edge_ribbons


def mixture_twins(vocab, names):
    """For each mixture naming a signal mineral: vocab ids of its twins, i.e. options that are the
    same mixture without that mineral (alunite+pyrophyllite -> alunite) or with it swapped for
    another mineral (alunite+pyrophyllite -> alunite+kaolinite)."""
    comps = [frozenset(v["components"] or [v["id"]]) for v in vocab]
    twins = {}
    for i, c in enumerate(comps):
        if len(c) < 2 or not (c & names):
            continue
        rest = [c - {t} for t in c & names]
        twins[i] = np.array([j for j, d in enumerate(comps) if j != i and not (d & names) and
                             any(d == r or (len(d) == len(c) and r < d) for r in rest)], int)
    return twins


def species_evidence(A, vocab, names, floor, rel, decay, margin=0.05):
    """(H,W) strongest evidence for any option naming one of `names`.
    Pure entries: fit relative to the winner, as before. Mixture entries: credited only for what
    the signal mineral adds, i.e. by how much the mixture out-fits its best-scoring twin in the
    same pixel's ranked list (full credit at a lead of `margin` x its fit). A mixture that only
    rides on its partner's fit (alunite+pyrophyllite trailing alunite+kaolinite) gives nothing."""
    hit = np.array([any(c in names for c in (v["components"] or [v["id"]])) for v in vocab] + [False])
    twins = mixture_twins(vocab, names)
    ids, sc = A["ids"], A["scores"]
    H, W, K = ids.shape
    q1 = np.where(ids[:, :, 0] >= 0, sc[:, :, 0], np.nan)
    out = np.zeros((H, W), np.float32)
    scf = sc.astype(np.float32)
    for k in range(K):
        code = ids[:, :, k]
        m = (code >= 0) & hit[np.clip(code, 0, None)]
        if not m.any():
            continue
        q = scf[:, :, k]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = q / q1
        ok = m & (q >= floor) & (r >= rel)
        e = q * np.clip((r - rel) / (1 - rel), 0, 1) * np.exp(-decay * k)
        for u in np.unique(code[ok]):
            if u not in twins:
                continue
            mu = ok & (code == u)
            tw = twins[u]
            qt = np.where(np.isin(ids, tw), scf, 0).max(-1) if tw.size else np.zeros((H, W), np.float32)
            lead = np.clip((q - qt) / np.maximum(margin * q, 1e-6), 0, 1)
            e = np.where(mu, e * lead, e)
        out = np.where(ok, np.maximum(out, e), out)
    return out


def shadow_weight(bright, valid, dim_ramp=0.30, edge_start=0.80, edge_full=0.95, edge_floor=0.2):
    """Per-pixel credit 0..1 that fades dim pixels and sharp brightness edges (slope breaks,
    sunlit/shadow mixing) instead of cutting them, so a strong sunlit-ridge hit still shows.
    dim:  brightness percentile p -> clip(p / dim_ramp, 0, 1)   (full credit above dim_ramp)
    edge: gradient percentile g  -> 1 - (1-edge_floor) * clip((g-edge_start)/(edge_full-edge_start), 0, 1)"""
    b = np.where(valid & np.isfinite(bright), bright, np.nan)
    ok = np.isfinite(b)
    w = np.zeros(b.shape, np.float32)
    if not ok.any():
        return w
    order = np.sort(b[ok])
    p = np.searchsorted(order, np.nan_to_num(b)) / order.size
    gy, gx = np.gradient(np.where(ok, b, np.nanmedian(b)))
    g = np.hypot(gx, gy) / (np.abs(b) + 1e-6)            # relative edge strength
    gs = np.sort(g[ok]); gp = np.searchsorted(gs, g) / gs.size
    dim = np.clip(p / dim_ramp, 0, 1)
    edge = 1 - (1 - edge_floor) * np.clip((gp - edge_start) / (edge_full - edge_start), 0, 1)
    w[ok] = (dim * edge)[ok]
    return w


def coherent(e, support):
    present = (e > 0).astype(np.float32)
    frac = (ndimage.uniform_filter(present, 3, mode="constant") * 9 - present) / 8
    return e * np.clip(frac / support, 0, 1)


def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.float32)


def build(A, vocab, sigs, floor, rel, decay, support, shade=None):
    out = {}
    def ev(names, penalise=True):
        e = species_evidence(A, vocab, set(names), floor, rel, decay)
        if shade is not None and penalise:
            e = e * shade
        return coherent(e, support)
    for name, s in sigs.items():
        if name.startswith("_"):
            continue
        if s["kind"] == "any":
            r = ev(s["members"], s.get("shadow_penalty", True))
        elif s["kind"] == "assemblage":
            fp = disk(s.get("radius", 2)) > 0
            parts = [ndimage.maximum_filter(ev(g), footprint=fp) for g in s["require"].values()]
            r = np.prod(parts, axis=0) ** (1.0 / len(parts))
            if s.get("boost"):
                r = r * (1 + s.get("boost_weight", 0.5) * ndimage.maximum_filter(ev(s["boost"]), footprint=fp))
            r = np.clip(r, 0, 1)
        elif s["kind"] == "ring":
            e = ev(s["members"])
            R, c = s["ring"], s["core"]
            core = disk(c)
            ring = disk(R); ring[R - c:R + c + 1, R - c:R + c + 1] -= core
            ring = np.clip(ring, 0, 1)
            cm = ndimage.convolve(e, core / core.sum(), mode="nearest")
            rm = ndimage.convolve(e, ring / ring.sum(), mode="nearest")
            # halo of mica stronger than its core (core altered past mica, or barren intrusion)
            r = np.clip(rm - cm, 0, None) * (rm > 0.2)
        else:
            raise ValueError(f"unknown kind {s['kind']} for {name}")
        if s.get("anomaly_pct"):
            # background-common assemblage: keep only what stands above the scene's own level
            nz = r[r > 0]
            t = np.percentile(nz, s["anomaly_pct"]) if nz.size else 0
            r = np.clip((r - t) / (1 - t + 1e-9), 0, 1)
        out[name] = r.astype(np.float32)
    return out


def heat_rgba(sig, sigs, min_strength=0.05):
    """Colour = strongest signal type, alpha = strength; transparent where nothing is lit."""
    names = list(sig)
    stack = np.stack([sig[n] for n in names], -1)
    top = stack.argmax(-1); strength = stack.max(-1)
    col = (np.array([sigs[n]["color"] for n in names], np.uint8))[top]
    a = (np.clip(strength / 0.6, 0, 1) ** 0.7 * 255).astype(np.uint8)
    a[strength < min_strength] = 0
    return np.concatenate([col, a[..., None]], -1).transpose(2, 0, 1)


def legend_png(path, sigs):
    """Key: one row per signal, colour ramp from faint to strong, label and members."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        f = ImageFont.truetype("arial.ttf", 15); fs = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        f = fs = ImageFont.load_default()
    rows = [(n, s) for n, s in sigs.items() if not n.startswith("_")]
    W, rh = 640, 46
    im = Image.new("RGB", (W, 34 + rh * len(rows) + 26), (255, 255, 255)); d = ImageDraw.Draw(im)
    d.text((10, 8), "Phase 3 signals: colour = type, strength = opacity (weak -> strong)", fill=(0, 0, 0), font=f)
    for i, (n, s) in enumerate(rows):
        y = 34 + i * rh
        for x in range(90):
            a = (x / 89) ** 0.7
            c = tuple(int(255 * (1 - a) + v * a) for v in s["color"])
            d.line([(10 + x, y + 4), (10 + x, y + 30)], fill=c)
        d.rectangle([10, y + 4, 99, y + 30], outline=(120, 120, 120))
        members = s.get("members") or [m for g in s.get("require", {}).values() for m in g[:2]] + s.get("boost", [])
        d.text((110, y + 2), s["label"] + ("" if s.get("in_heat", True) else "  [own layer only]"), fill=(0, 0, 0), font=f)
        d.text((110, y + 21), ", ".join(members), fill=(90, 90, 90), font=fs)
    d.text((10, im.height - 20), "transparent = no evidence (score < 0.05); full colour = score >= 0.6",
           fill=(90, 90, 90), font=fs)
    im.save(path)


def heat_png(path, sig, sigs, bright, valid):
    from PIL import Image
    b = np.nan_to_num(bright, nan=0.0)
    lo, hi = np.percentile(b[valid], [2, 98]) if valid.any() else (0, 1)
    g = np.clip((b - lo) / (hi - lo + 1e-9), 0, 1) * 0.45
    rgb = np.repeat(g[..., None], 3, axis=2)
    names = list(sig)
    stack = np.stack([sig[n] for n in names], -1)
    top = stack.argmax(-1); strength = stack.max(-1)
    col = np.array([sigs[n]["color"] for n in names], np.float32) / 255
    a = np.clip(strength / 0.6, 0, 1)[..., None] ** 0.7
    rgb = rgb * (1 - a) + col[top] * a
    rgb[~valid] = 0
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--signals", default=str(Path(__file__).resolve().parent / "config" / "signals.json"))
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument("--rel", type=float, default=0.90)
    ap.add_argument("--decay", type=float, default=0.05)
    ap.add_argument("--support", type=float, default=0.34)
    ap.add_argument("--dark-pct", type=float, default=10,
                    help="drop pixels darker than this percentile of scene brightness (shadow artefacts)")
    ap.add_argument("--no-shadow-penalty", action="store_true",
                    help="skip the dim/edge fade (signals can also set shadow_penalty: false)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--previews", action="store_true",
                    help="also write PNG previews (heat, legend, one per signal) and signals.npz")
    a = ap.parse_args(argv)
    run = Path(a.run)
    sigs = json.loads(Path(a.signals).read_text())
    meta, A, vocab = load_run(run)
    valid = A["ids"][:, :, 0] >= 0
    b = A["brightness"]
    lit = valid & np.isfinite(b)
    if a.dark_pct > 0 and lit.any():
        lit &= b >= np.percentile(b[lit], a.dark_pct)
    for k in ("ids",):
        A[k] = np.where(lit[..., None], A[k], -2)
    shade = None if a.no_shadow_penalty else shadow_weight(A["brightness"], valid)
    sig = build(A, vocab, sigs, a.floor, a.rel, a.decay, a.support, shade)
    # Surgical edge clean-up: blank a signal only along a swath edge where it forms a thin
    # edge-parallel ribbon (bad edge spectra), only as wide as the ribbon. Nothing else changes.
    swath = A["ids"][:, :, 0] > -2
    dl, dr = edge_distance(swath)
    edge_cut = {}
    for n in sig:
        cut = edge_ribbons(sig[n] > 0.05, swath)
        edge_cut[n] = cut
        for side, d in (("left", dl), ("right", dr)):
            if cut[side]:
                sig[n] = np.where((d >= 0) & (d < cut[side]), 0.0, sig[n])
    print("edge ribbons blanked (columns per side):", {n: c for n, c in edge_cut.items() if any(c.values())} or "none", flush=True)
    od = run / ("signals" + (f"_{a.tag}" if a.tag else "")); od.mkdir(exist_ok=True)
    names = list(sig)
    # One single-band GeoTIFF per signal, so each is its own layer; publish.py turns
    # them into styled polygon layers in <area>_signals.gpkg.
    for n in names:
        write_tif(od / product(run, n), np.where(valid, sig[n], np.nan).astype(np.float32)[None],
                  meta, nodata=np.nan, band_names=[n])
    heat_sig = {n: sig[n] for n in names if sigs[n].get("in_heat", True)}
    if a.previews:
        np.savez_compressed(od / "signals.npz", names=np.array(names), valid=valid, **sig)
        legend_png(od / "legend.png", sigs)
        heat_png(od / "heat.png", heat_sig, sigs, A["brightness"], valid)
        for n in names:
            heat_png(od / f"signal_{n}.png", {n: sig[n]}, sigs, A["brightness"], valid)
    nv = max(int(valid.sum()), 1)
    summ = {n: dict(lit_pct=round(100 * float((sig[n][valid] > 0.05).sum()) / nv, 3),
                    strong_pct=round(100 * float((sig[n][valid] > 0.3).sum()) / nv, 3),
                    max=round(float(sig[n].max()), 3), edge_cut=edge_cut[n]) for n in names}
    (od / product(run, od.name, ".json")).write_text(json.dumps(
        dict(summary=summ, settings=dict(vars(a), signals_def=sigs)), indent=1))
    print(json.dumps(summ, indent=1)); print("wrote", od)


if __name__ == "__main__":
    main()
