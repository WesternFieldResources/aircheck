"""Give cluster maps meaningful, comparable colours, keyed by mineral family.

    python aircheck/recolor.py RUNDIR CLUSTERDIR [CLUSTERDIR ...]

Every cluster's colour comes from what it is made of, measured the same way for every map:
its pixels' mean family shares (fingerprint.npz "family"), whether the map was clustered on
species or on families. So the same blend gets the same colour in both maps.

Colour = blend of fixed family colours (config/family_colors.json), weighted by share x boost
(straight, not squared), so the dominant family sets the hue and runners-up tint it in proportion.
Clusters are then separated in shade (lightness/saturation) around their own blended hue, so hue keeps
its meaning. Rare, telling families (_boost) count extra so they show through.

Rewrites the colormap of CLUSTERDIR/<area>_<flight>_<CLUSTERDIR>.tif, updates its _legend.csv (r, g, b, families)
(--previews: also CLUSTERDIR/legend.png). Cluster ids and pixels are unchanged.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import low_priority, product

CFG = Path(__file__).resolve().parent / "config" / "family_colors.json"


def species_palette(species, palette, other, families):
    """Each species = its own shade of its family colour: siblings spread in hue and
    lightness around the family hue, so the map still reads by family at a glance."""
    import colorsys
    member_of = {m: f for f, ms in families.items() if not f.startswith("_") for m in ms}
    groups = {}
    for s in species:
        groups.setdefault(member_of.get(s, s), []).append(s)
    out = {}
    for fam, members in groups.items():
        base = np.array(palette.get(fam, other), float) / 255
        h, l, sat = colorsys.rgb_to_hls(*base)
        n = len(members)
        for i, s in enumerate(sorted(members)):
            if n == 1:
                out[s] = palette.get(fam, other); continue
            t = i / (n - 1) - 0.5                              # -0.5 .. 0.5
            hh = (h + 0.10 * t) % 1
            ll = float(np.clip(l + (0.30 if i % 2 else -0.22) * (0.5 + abs(t)), 0.18, 0.88))
            out[s] = [int(round(v * 255)) for v in colorsys.hls_to_rgb(hh, ll, sat)]
    return out, member_of


def swayze_colour(share, species, cfg, member_of):
    """Score a cluster's species shares against each Swayze class recipe (cosine, with
    sibling species from the same family counting half). Clear match -> his colour;
    otherwise blend the two nearest classes."""
    classes = cfg["_classes"]
    names = list(classes)
    S = len(species)
    M = np.zeros((len(names), S))
    for k, n in enumerate(names):
        rec = classes[n]["recipe"]
        fams = {member_of.get(s, s) for s in rec}
        for j, s in enumerate(species):
            if s in rec:
                M[k, j] = rec[s]
            elif member_of.get(s, s) in fams:
                M[k, j] = 0.5 * max(v for r, v in rec.items() if member_of.get(r, r) == member_of.get(s, s))
    x = np.asarray(share, float)
    sim = (M @ x) / (np.linalg.norm(M, axis=1) * max(np.linalg.norm(x), 1e-12) + 1e-12)
    o = np.argsort(-sim)
    a, b = o[0], o[1]
    if sim[a] >= cfg.get("_match", 0.6) or sim[b] <= 0:
        return list(classes[names[a]]["rgb"]), names[a], float(sim[a])
    wa, wb = sim[a] ** 2, sim[b] ** 2
    rgb = (np.array(classes[names[a]]["rgb"]) * wa + np.array(classes[names[b]]["rgb"]) * wb) / (wa + wb)
    return [int(round(v)) for v in rgb], f"{names[a]} ~ {names[b]}", float(sim[a])


def family_shares(run, labels, key="family"):
    d = np.load(Path(run) / "fingerprint" / "fingerprint.npz")
    ev = d[key].astype(np.float32); names = [str(x) for x in d[key + "_names"]]
    tot = ev.sum(-1, keepdims=True)
    share = ev / np.maximum(tot, 1e-9)
    ids = np.unique(labels[labels > 0])
    flat_l = labels.ravel(); flat_s = share.reshape(-1, share.shape[-1])
    out = {}
    for c in ids:
        out[int(c)] = flat_s[flat_l == c].mean(0)
    return out, names


def mix(share, names, palette, other, boost, max_shift=0.08, rare_min=0.2):
    """Dominant wins: the family with the largest share sets the hue and keeps its saturation.
    Runners-up only nudge the hue toward their own (at most max_shift of the colour wheel, ~29 deg, only toward neighbouring non-pale hues, so yellow
    slides toward chlorite green but kaolin only pales it) and pull lightness toward theirs. Averaging RGB made opposite colours
    cancel (carbonate blue + mica yellow = grey, iron red + pale clay = salmon).
    Boosted (rare) families can take over the hue only once their own share reaches rare_min; below that the
    boost just strengthens their nudge, so a 12% silica trace tints a playa instead of turning it cyan."""
    import colorsys
    s = share.astype(np.float64)
    e = s * np.array([boost.get(n, 1.0) for n in names])
    if e.sum() <= 0:
        return np.array(other, np.float64)
    hls = [colorsys.rgb_to_hls(*(np.asarray(palette.get(n, other), float) / 255)) for n in names]
    lead = np.where((s >= rare_min) | (np.array([boost.get(n, 1.0) for n in names]) == 1.0), e, s)
    d = int(np.argmax(lead)); h0, l0, s0 = hls[d]
    dh, dark, lw, ls = 0.0, 0.0, e[d], e[d] * l0
    for j in np.flatnonzero(e > 0):
        if j == d:
            continue
        hj, lj, sj = hls[j]
        t = e[j] / (e[d] + e[j])
        gap = ((hj - h0 + 0.5) % 1) - 0.5
        if sj > 0.15 and (lj < 0.75 or l0 >= 0.7) and abs(gap) <= 0.25:  # pull only toward NEIGHBOURING hues; pale ones only pull pale leaders (kaolin->alunite)
            dh += t * gap                                  # opposite hues (mica vs carbonate) only shift lightness
            if lj < l0 - 0.05:
                dark += t * abs(gap)                       # only a DARKER neighbour (chlorite under mica) dulls the colour
        lw += e[j]; ls += e[j] * lj
    shift = float(np.clip(0.5 * dh, -max_shift, max_shift))
    dull = min(0.5 * dark, max_shift)
    h = (h0 + shift) % 1
    l = 0.5 * l0 + 0.5 * ls / lw - 1.5 * dull               # mica->chlorite goes olive, not acid; kaolin->alunite stays clean
    s0 = s0 * (1 - 3 * dull)                                 # (no mauve: pale-to-pale shifts keep lightness and saturation)
    return np.array(colorsys.hls_to_rgb(h, l, s0)) * 255


def separate(rgb, sizes, min_delta):
    from skimage.color import rgb2lab, lab2rgb
    lab = rgb2lab((np.array(rgb)[None] / 255.0))[0]
    order = np.argsort(-np.array(sizes))           # big clusters keep their colour
    for _ in range(40):
        moved = False
        for a in range(len(lab)):
            for b in range(len(lab)):
                if a >= b:
                    continue
                if np.linalg.norm(lab[a] - lab[b]) < min_delta:
                    i = b if list(order).index(b) > list(order).index(a) else a
                    j = a if i == b else b
                    step = 8 if lab[i, 0] <= lab[j, 0] and lab[i, 0] > 25 else -8
                    step = -abs(step) if lab[i, 0] <= lab[j, 0] else abs(step)
                    lab[i, 0] = np.clip(lab[i, 0] + step, 18, 92)
                    moved = True
        if not moved:
            break
    return [tuple(int(round(v)) for v in np.clip(lab2rgb(l[None, None])[0, 0] * 255, 0, 255)) for l in lab]


def spread(raw, fam_share, sp_share, sizes, min_delta=10.0):
    """Family and species maps: each cluster keeps ITS OWN blended colour; only if it is within min_delta (CIE Lab)
    of a colour already used (largest clusters first) does it move, to the nearest shade of its own hue that is
    distinct. Dark shades may be deep and
    saturated (navy, wine); pale shades are capped so they never go neon.
    (Previously a cluster could take any hue within +-0.15 of its family group at full saturation, which
    turned e.g. a carbonate-chlorite cluster violet: contrast with no meaning.)"""
    import colorsys
    from skimage.color import rgb2lab
    out = [None] * len(raw); used = []
    for i in np.argsort(-np.asarray(sizes)):
        h0, l0, s0 = colorsys.rgb_to_hls(*(np.asarray(raw[i], float) / 255))
        C = [tuple(int(round(v)) for v in raw[i])]
        # greyish blends stay greyish (their hue is weak, so saturating them would invent a colour)
        for dh in (-0.02, 0.0, 0.02):
            for l in np.linspace(max(0.18, l0 - 0.4), min(0.88, l0 + 0.4), 17):
                cap = 0.95 if l < 0.45 else (0.9 if l < 0.7 else 0.75)   # pale may be bright (Cerbat roads), not neon
                for sa in (0.75 * s0, s0, s0 + 0.15 * (s0 > 0.3)):
                    C.append(tuple(int(round(v * 255)) for v in
                                   colorsys.hls_to_rgb((h0 + dh) % 1, l, min(sa, cap))))
        C = np.array(C); L = rgb2lab(C[None] / 255.0)[0]
        # Keep the blend unless it is nearly identical to a colour already used; then take the closest shade that
        # is just distinct. Maximal spreading made same-family neighbours alternate light/dark (salt-and-pepper)
        # and drowned the between-family contrast that makes e.g. Cerbat's gold roads cut through navy.
        far = np.min(np.linalg.norm(L[:, None] - np.array(used)[None], axis=2), 1) if used else np.full(len(L), 99.0)
        ok = far >= min_delta
        drift = np.linalg.norm(L - L[0], axis=1)
        k = 0 if ok[0] else int(np.argmin(np.where(ok, drift, 1e9 - far)))
        out[i] = tuple(int(v) for v in C[k]); used.append(L[k])
    return out


def describe(share, names, top=4, floor=0.03):
    o = np.argsort(-share)
    return ", ".join(f"{names[i]} {100 * share[i]:.0f}%" for i in o[:top] if share[i] >= floor)


def legend_png(path, rows, title):
    from PIL import Image, ImageDraw, ImageFont
    try:
        f = ImageFont.truetype("arial.ttf", 14); fs = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        f = fs = ImageFont.load_default()
    rh = 34
    im = Image.new("RGB", (900, 34 + rh * len(rows)), (255, 255, 255)); d = ImageDraw.Draw(im)
    d.text((10, 8), title, fill=(0, 0, 0), font=f)
    for i, r in enumerate(rows):
        y = 32 + i * rh
        d.rectangle([10, y + 3, 58, y + 29], fill=(r["r"], r["g"], r["b"]), outline=(90, 90, 90))
        d.text((66, y + 2), f"{r['cluster']:>2}  {100 * float(r['share']):4.1f}%   {r['families']}", fill=(0, 0, 0), font=f)
        d.text((66, y + 19), r["fingerprint"], fill=(100, 100, 100), font=fs)
    im.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("clusterdirs", nargs="+")
    ap.add_argument("--min-delta", type=float, default=10.0, help="minimum CIE Lab distance between clusters")
    ap.add_argument("--by", choices=["family", "species", "swayze"], default="family",
                    help="species = each species its own shade of its family colour; "
                         "swayze = Swayze 2014 legend colours where a cluster matches his class, blends otherwise")
    ap.add_argument("--previews", action="store_true", help="also write legend.png")
    a = ap.parse_args(argv)
    low_priority()
    import rasterio
    cfg = json.loads(CFG.read_text())
    palette = {k: v for k, v in cfg.items() if not k.startswith("_")}
    other = cfg["_other"]; boost = cfg.get("_boost", {})
    families = json.loads((CFG.parent / "families.json").read_text())
    for cd in a.clusterdirs:
        cd = Path(a.run) / cd
        tif = cd / product(a.run, cd.name)
        if not tif.exists():
            tif = cd / "cluster_pixel.tif"                     # runs made before the naming change
        with rasterio.open(tif) as s:
            labels = s.read(1)
        shares, names = family_shares(a.run, labels)
        if a.by in ("species", "swayze"):
            sshares, snames = family_shares(a.run, labels, "species")
            spal, member_of = species_palette(snames, palette, other, families)
            sboost = {s: boost.get(member_of.get(s, s), boost.get(s, 1.0)) for s in snames}
        leg = cd / product(a.run, cd.name + "_legend", ".csv")
        if not leg.exists():
            leg = cd / "legend.csv"                            # runs made before the naming change
        with open(leg, newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows = [r for r in rows if int(r["cluster"]) in shares]
        if a.by == "swayze":
            scfg = json.loads((CFG.parent / "swayze_classes.json").read_text())
            sw = [swayze_colour(sshares[int(r["cluster"])], snames, scfg, member_of) for r in rows]
            raw = [s[0] for s in sw]
        elif a.by == "species":
            raw = [mix(sshares[int(r["cluster"])], snames, spal, other, sboost) for r in rows]
        else:
            raw = [mix(shares[int(r["cluster"])], names, palette, other, boost) for r in rows]
        # In the Swayze key a shared class colour is the point, so don't push matches apart.
        if a.by == "swayze":
            cols = raw                       # a shared class colour is the point
        else:
            fs = np.array([shares[int(r["cluster"])] for r in rows])
            cols = spread(raw, fs, fs, [int(r["pixels"]) for r in rows], a.min_delta)
        for i, (r, c) in enumerate(zip(rows, cols)):
            r["r"], r["g"], r["b"] = c
            r["families"] = describe(shares[int(r["cluster"])], names)
            if a.by in ("species", "swayze"):
                r["fingerprint"] = describe(sshares[int(r["cluster"])], snames, top=6)
            if a.by == "swayze":
                r["families"] = "%s (match %.2f)" % (sw[i][1], sw[i][2])
        # order legend by colour family so similar blends sit together
        rows.sort(key=lambda r: (r["families"].split(" ")[0], -float(r["share"])))
        with rasterio.open(tif, "r+") as s:
            s.write_colormap(1, {0: (0, 0, 0, 0), **{int(r["cluster"]): (r["r"], r["g"], r["b"], 255) for r in rows}})
        with open(leg, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["cluster", "pixels", "share", "families", "fingerprint", "r", "g", "b"],
                               extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        key = {"species": "dominant family hue; clusters sharing it spread on a hue x lightness grid",
               "swayze": "Swayze 2014 legend where matched; '~' = blend of two nearest classes",
               "family": "dominant family hue; clusters sharing it get maximally distinct shades"}[a.by]
        if a.previews:
            legend_png(cd / "legend.png", rows, f"{cd.name}: colour = {key}")
        print("recoloured", tif)


if __name__ == "__main__":
    main()
