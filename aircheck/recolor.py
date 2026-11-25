"""Give cluster maps meaningful, comparable colours, keyed by mineral family.

    python aircheck/recolor.py RUNDIR CLUSTERDIR [CLUSTERDIR ...]

Every cluster's colour comes from what it is made of, measured the same way for every map:
its pixels' mean family shares (fingerprint.npz "family"), whether the map was clustered on
species or on families. So the same blend gets the same colour in both maps.

Colour = blend of fixed family colours (config/family_colors.json), weighted by (share x boost) squared,
so the dominant family sets the hue and the runner-up tints it. Clusters that end up too
similar (CIE Lab distance < --min-delta) are pushed apart in lightness only, so hue keeps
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


def mix(share, names, palette, other, boost):
    w = (share.astype(np.float64) * np.array([boost.get(n, 1.0) for n in names])) ** 2
    cols = np.array([palette.get(n, other) for n in names], np.float64)
    return (w[:, None] * cols).sum(0) / max(w.sum(), 1e-12)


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


def spread(raw, fam_share, sp_share, sizes):
    """Family and species maps: each cluster keeps its dominant family's hue (within +-0.02 per member, at most
    +-0.15, of the group's mean blended hue) but its shade is chosen to be as far as possible (CIE Lab) from every colour
    already used: largest clusters first, farthest-point choice over a hue x lightness x saturation
    grid. Clusters alone in their family keep their blended colour."""
    import colorsys
    from skimage.color import rgb2lab
    n = len(raw); dom = np.argmax(fam_share, 1)
    lab = lambda c: rgb2lab(np.asarray(c, float)[None, None] / 255.0)[0, 0]
    cand = {}
    for g in np.unique(dom):
        idx = np.flatnonzero(dom == g)
        h0, _, _ = colorsys.rgb_to_hls(*(np.mean([raw[i] for i in idx], 0) / 255))
        w = min(0.15, 0.02 * len(idx))                 # small groups stay close to their family hue
        rgb = [] if len(idx) == 1 else [tuple(int(round(v * 255)) for v in colorsys.hls_to_rgb((h0 + dh) % 1, l, sa))
               for dh in np.linspace(-w, w, 13) for l in np.linspace(0.22, 0.86, 17) for sa in (0.45, 0.7, 0.95)]
        rgb = [tuple(int(round(v)) for v in raw[i]) for i in idx] + rgb      # the blended colours are candidates too
        cand[g] = (np.array(rgb), rgb2lab(np.array(rgb)[None] / 255.0)[0])
    out = [None] * n; used = []
    for i in np.argsort(-np.asarray(sizes)):
        C, L = cand[dom[i]]
        if not used:
            k = int(np.argmin(np.linalg.norm(L - lab(raw[i]), axis=1)))   # biggest cluster: closest to its blend
        else:
            k = int(np.argmax(np.min(np.linalg.norm(L[:, None] - np.array(used)[None], axis=2), 1)))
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
    ap.add_argument("--min-delta", type=float, default=12.0, help="minimum CIE Lab distance between clusters")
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
            cols = spread(raw, fs, fs, [int(r["pixels"]) for r in rows])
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
