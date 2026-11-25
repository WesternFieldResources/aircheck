"""Build per-pixel mineral-evidence fingerprints from saved bandcheck rankings.

Cheap and repeatable: re-run with different settings without re-ranking.

    python aircheck/fingerprint.py RUNDIR [--decay .35] [--families aircheck/config/families.json]
        [--mixture split|full] [--family-signatures 1.0] [--tag NAME]

Per option at rank r with fit q:      e = exp(-decay * (r - 1)) * q, and only if q >= --floor (common.FLOOR);
                                      a pixel with no option at or above it is no data ("empty").
Mixture options credit each component e / n_components (--mixture split) or e (full).
Species evidence = strongest e over all options naming that species.
Family evidence  = soft-OR over member species, 1 - prod(1 - e_i), capped by the
                   strongest member + (1 - strongest) * redundancy, so near-duplicate
                   matches (five micas from the same 2.2 um feature) do not stack up.
                   Direct family-labelled source cases (bandcheck `information.families`)
                   join the soft-OR, weighted by --family-signatures.
This is an evidence index, not an abundance.

Writes RUNDIR/fingerprint[_TAG]/:
    fingerprint.npz   family (H,W,F) float32, species (H,W,S) float16, valid, empty, brightness, names
    <area>_<flight>_families.tif  one band per family (GeoTIFF, UTM 11N)
    settings.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_run, write_tif, product, FLOOR


def build(meta, A, vocab, families, decay=0.35, mixture="split", fam_sig=1.0, redundancy=0.25, block=40000, floor=FLOOR):
    member_of = {m: f for f, ms in families.items() if not f.startswith("_") for m in ms}
    # species index (every component that appears in a mineral/mixture option)
    species = sorted({c for v in vocab if v["level"] in ("species", "mixture") for c in (v["components"] or [v["id"]])})
    s_idx = {s: i for i, s in enumerate(species)}
    fam_names = sorted({member_of.get(s, s) for s in species} | {v["id"] for v in vocab if v["level"] == "family"})
    f_idx = {f: i for i, f in enumerate(fam_names)}
    V, S, F = len(vocab), len(species), len(fam_names)

    share = np.zeros((V + 1, S), np.float32)            # option -> species credit share (last row = empty)
    for o, v in enumerate(vocab):
        if v["level"] not in ("species", "mixture"):
            continue
        comps = v["components"] or [v["id"]]
        for c in comps:
            share[o, s_idx[c]] = 1.0 / len(comps) if (mixture == "split" and len(comps) > 1) else 1.0
    sp_fam = np.zeros((S, F), bool)
    for s in species:
        sp_fam[s_idx[s], f_idx[member_of.get(s, s)]] = True
    famsig = np.full(V + 1, -1, np.int32)                # option -> family index for direct family cases
    for o, v in enumerate(vocab):
        if v["level"] == "family" and v["id"] in f_idx:
            famsig[o] = f_idx[v["id"]]

    ids, sc = A["ids"], A["scores"]
    H, W, K = ids.shape
    flat_ids = ids.reshape(-1, K); flat_sc = sc.reshape(-1, K)
    flat_x = A["xids"].reshape(-1, K); flat_xs = A["xscores"].reshape(-1, K)
    N = H * W
    fam = np.zeros((N, F), np.float32); spe = np.zeros((N, S), np.float16)
    w = np.exp(-decay * np.arange(K)).astype(np.float32)
    for b0 in range(0, N, block):
        b1 = min(N, b0 + block)
        sp = np.zeros((b1 - b0, S), np.float32)
        for k in range(K):
            code = flat_ids[b0:b1, k]
            ok = (code >= 0) & (flat_sc[b0:b1, k] >= floor)     # below the cutoff = no data
            if not ok.any():
                continue
            e = np.where(ok, flat_sc[b0:b1, k] * w[k], 0)
            np.maximum(sp, share[np.where(ok, code, V)] * e[:, None], out=sp)
        spe[b0:b1] = sp
        # soft-OR within family, limited redundancy
        for f in range(F):
            m = sp[:, sp_fam[:, f]]
            if m.shape[1] == 0:
                top = np.zeros(b1 - b0, np.float32); orv = top
            else:
                top = m.max(1); orv = 1 - np.prod(1 - np.clip(m, 0, 1), 1)
            fam[b0:b1, f] = np.minimum(orv, top + (1 - top) * redundancy)
        if fam_sig > 0:
            for k in range(K):
                code = flat_x[b0:b1, k]
                code = np.where(flat_xs[b0:b1, k] >= floor, code, -1)
                fi = famsig[np.where(code >= 0, code, V)]
                hit = fi >= 0
                if hit.any():
                    rows = np.nonzero(hit)[0]
                    e = np.clip(flat_xs[b0:b1, k][rows] * fam_sig, 0, 1)
                    cur = fam[b0 + rows, fi[rows]]
                    fam[b0 + rows, fi[rows]] = 1 - (1 - cur) * (1 - e)
    valid = (ids[:, :, 0] > -2)
    # empty = ranked, but nothing reached the cutoff: no data, left out of clusters and maps
    empty = valid & ((ids[:, :, 0] == -1) | ~(spe.reshape(H, W, S).max(-1) > 0) & ~(fam.reshape(H, W, F).max(-1) > 0))
    return dict(family=fam.reshape(H, W, F), species=spe.reshape(H, W, S), valid=valid, empty=empty,
                brightness=A["brightness"], family_names=fam_names, species_names=species)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--decay", type=float, default=0.35)
    ap.add_argument("--families", default=str(Path(__file__).resolve().parent / "config" / "families.json"))
    ap.add_argument("--mixture", choices=["split", "full"], default="split")
    ap.add_argument("--family-signatures", type=float, default=1.0)
    ap.add_argument("--redundancy", type=float, default=0.25)
    ap.add_argument("--tag", default="")
    ap.add_argument("--floor", type=float, default=FLOOR, help="fit cutoff: options below it count as no data")
    a = ap.parse_args(argv)
    meta, A, vocab = load_run(a.run)
    fams = json.loads(Path(a.families).read_text())
    fp = build(meta, A, vocab, fams, a.decay, a.mixture, a.family_signatures, a.redundancy, floor=a.floor)
    out = Path(a.run) / ("fingerprint" + (f"_{a.tag}" if a.tag else "")); out.mkdir(exist_ok=True)
    np.savez_compressed(out / "fingerprint.npz", family=fp["family"], species=fp["species"], valid=fp["valid"],
                        empty=fp["empty"], brightness=fp["brightness"],
                        family_names=np.array(fp["family_names"]), species_names=np.array(fp["species_names"]))
    fam = np.where(fp["valid"][..., None], fp["family"], np.nan).transpose(2, 0, 1).astype(np.float32)
    write_tif(out / product(a.run, "families"), fam, meta, nodata=np.nan, band_names=fp["family_names"])
    (out / "settings.json").write_text(json.dumps(dict(vars(a), n_vocab=len(vocab)), indent=1))
    v = fp["valid"]
    print(f"{v.sum()} valid px, {fp['empty'].sum()} with no options; {len(fp['family_names'])} families")
    means = fp["family"][v & ~fp["empty"]].mean(0)
    for i in np.argsort(-means)[:12]:
        print(f"  {fp['family_names'][i]:20s} mean evidence {means[i]:.3f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
