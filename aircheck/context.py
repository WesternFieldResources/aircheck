"""Additive context pass: per-pixel fits for bandcheck's non-mineral cases.

bandcheck deliberately keeps vegetation, water/ice/snow, desert varnish, plastics, gases etc.
out of the mineral ranking. This pass scores all of those cases with bandcheck's own
measurement + case evaluator (no change to src/), so downstream algorithms can discount
"it's just greener / wetter / varnished here". It never touches the mineral rankings.

    python aircheck/context.py CUBE.hdr OUTDIR [--rows 0:2100] [--workers 22] [--chunk 8]

Per chunk (OUTDIR/chunks/rows_<a>_<b>.npz):
    fit    (r, c, n_cases) float16   aggregate fit after constraints (nan = no fit computed)
    state  (r, c, n_cases) int8      0 unknown, 1 supported, 2 ruled_out, 3 other, -2 nodata pixel
OUTDIR/cases.json lists the cases (order = last axis) with their materials and group.
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.environ.get("BANDCHECK_SRC"):                  # optional: use a bandcheck checkout instead of the installed package
    sys.path.insert(0, os.environ["BANDCHECK_SRC"])
from rank import open_cube, pixel_rows

STATES = {"unknown": 0, "supported": 1, "ruled_out": 2}
_G = {}


def context_plan():
    from bandcheck.recommend import RULES, mineral_case
    P = dict(RULES.plans)
    cases = [k for k in RULES.scope if not mineral_case(P[k])]
    need, pend = set(cases), list(cases)
    while pend:
        for f in P[pend.pop()]["features"]:
            for d in f.get("dependency_cases", []):
                if d in P and d not in need:
                    need.add(d); pend.append(d)
    plan = SimpleNamespace(plans=[(k, v) for k, v in P.items() if k in need], bindings=RULES.bindings)
    return RULES, cases, plan, P


def _init(hdr_path):
    from bandcheck.measure import measure
    from bandcheck.rule_cases import HypothesisEvaluator
    RULES, cases, plan, _ = context_plan()
    mm, il, wl, bbl, _, _ = open_cube(hdr_path)
    order = np.argsort(wl, kind="stable"); keep, last = [], -1.0
    for i in order:
        if bbl[i] > 0 and wl[i] > last:
            keep.append(i); last = wl[i]
    _G.update(measure=measure, HE=HypothesisEvaluator, RULES=RULES, cases=cases, plan=plan,
              mm=mm, il=il, wl=wl[keep], keep=np.array(keep))


def _work(args):
    r0, r1, cols, outfile, scale = args
    block = pixel_rows(_G["mm"], _G["il"], r0, r1)[:, cols[0]:cols[1]][:, :, _G["keep"]].astype(np.float64) * scale
    R, C = block.shape[:2]; N = len(_G["cases"])
    fit = np.full((R, C, N), np.nan, np.float16); state = np.zeros((R, C, N), np.int8)
    for i in range(R):
        for j in range(C):
            s = block[i, j]
            good = np.isfinite(s) & (s > -1) & (s < 5)
            if good.sum() < 0.8 * len(s) or np.nanmax(np.abs(s)) == 0:
                state[i, j] = -2; continue
            s = np.where(good, np.clip(s, 0, None), np.nan)
            try:
                ev = _G["HE"](_G["measure"](_G["wl"], s, _G["plan"]), _G["RULES"])
            except Exception:
                state[i, j] = -2; continue
            for n, k in enumerate(_G["cases"]):
                tr = ev.evaluate(k, None)
                f = ((tr.get("aggregate") or {}).get("after_constraints") or {}).get("fit")
                if f is not None:
                    fit[i, j, n] = f
                state[i, j, n] = STATES.get(tr.get("state"), 3)
    np.savez_compressed(outfile, fit=fit, state=state)
    return outfile


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("hdr"); p.add_argument("out")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--rows", default=None); p.add_argument("--cols", default=None)
    p.add_argument("--chunk", type=int, default=8)
    a = p.parse_args(argv)
    mm, il, wl, bbl, hdr, (L, S, B) = open_cube(a.hdr)
    rows = [int(x) for x in a.rows.split(":")] if a.rows else [0, L]
    cols = [int(x) for x in a.cols.split(":")] if a.cols else [0, S]
    mid = pixel_rows(mm, il, L // 2, L // 2 + 1)[0]; v = mid[np.isfinite(mid) & (mid > 0)]
    scale = 1e-4 if v.size and np.median(v) > 50 else 1.0
    _, cases, _, P = context_plan()
    out = Path(a.out); (out / "chunks").mkdir(parents=True, exist_ok=True)
    (out / "cases.json").write_text(json.dumps([dict(case=k, group=P[k]["group"], materials=P[k]["materials"]) for k in cases], indent=1))
    (out / "meta.json").write_text(json.dumps(dict(hdr=str(Path(a.hdr).resolve()), rows=rows, cols=cols, step=1,
                                                   scale=scale, map_info=hdr.get("map info")), indent=1))
    jobs = []
    for r0 in range(rows[0], rows[1], a.chunk):
        r1 = min(r0 + a.chunk, rows[1]); f = out / "chunks" / f"rows_{r0:05d}_{r1:05d}.npz"
        if not f.exists():
            jobs.append((r0, r1, cols, str(f), scale))
    print(f"{len(jobs)} chunks, {len(cases)} context cases, {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.hdr,)) as pool:
        for n, f in enumerate(pool.imap_unordered(_work, jobs), 1):
            el = time.time() - t0
            print(f"[{n}/{len(jobs)}] {Path(f).name}  elapsed {el/60:.1f} min  eta {el/n*(len(jobs)-n)/60:.1f} min", flush=True)
    print("done")


if __name__ == "__main__":
    main()
