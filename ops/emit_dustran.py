"""One command: an EMIT granule -> (DUSTRAN reflectance | NASA L2A reflectance) -> bandcheck maps for QGIS.

    python ops/emit_dustran.py RAD.nc OBS.nc AREA [--aod 0.05] [--angstrom 1.2] [--workers 16] [--fresh-gas]
    python ops/emit_dustran.py --nasa-rfl L2A_RFL.nc AREA [--workers 16]

AREA is the output folder name under the areas folder (aircheck/paths.py). Logged to AREA/_work/pipeline.log.
DUSTRAN mode:
  1. aircheck/emit.py: radiance + OBS onto EMIT's own lat/lon map grid (GLT, no resampling),
     in the AVIRIS-NG file layout DUSTRAN reads (float32 BIL radiance, float64 BIP obs_ort).
  2. geometry: ground = median DEM elevation of the granule (location/elev), rounded to 10 m;
     sensor = 120 km (top of the standard atmosphere: EMIT orbits at ~400 km, above all of it).
  3. line-by-line gas optical depths for that geometry (reused if ground and sensor match).
  4. DUSTRAN whole-scene correction, band shift fitted from the scene, CO2 for the year, dust AOD,
     water table up to --water-max x standard (default 4; DUSTRAN's own default 2.5 clamped 45% of
     the humid 2024-08-02 Montana scene). Pixels at the table top are counted and flagged above 1%.
     Single spectrometer, so the seam check reports none. No station check (Classic-only for now).
  5. bandcheck: rank, fingerprint, species clusters (recoloured), signals, basemap, publish.
"""
import argparse, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from aircheck.paths import AREAS, WORK, DUSTRAN, DPY, DUSTRAN_DATA, QGIS   # see aircheck/paths.py
BPY = sys.executable
CONV = WORK / "emit"
TAU = DUSTRAN_DATA / "tau"
CUBES = DUSTRAN_DATA / "cubes"
SENSOR_KM = 120.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="RAD.nc OBS.nc AREA, or with --nasa-rfl: L2A.nc AREA")
    ap.add_argument("--nasa-rfl", action="store_true")
    ap.add_argument("--aod", type=float, default=0.05); ap.add_argument("--angstrom", type=float, default=1.2)
    ap.add_argument("--water-max", type=float, default=4.0, help="DUSTRAN water table top (x standard profile)")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--fresh-gas", action="store_true")
    a = ap.parse_args()
    *ncs, area_name = a.files
    area = AREAS / area_name
    (area / "_work").mkdir(parents=True, exist_ok=True)
    logf = open(area / "_work" / "pipeline.log", "a", buffering=1)

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True); logf.write(line + "\n")

    def sh(cmd, cwd):
        log("$ " + " ".join(map(str, cmd)))
        p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if "Warning" not in line and "warnings.warn" not in line:
                logf.write(line); print(line, end="", flush=True)
        if p.wait():
            raise SystemExit(f"failed ({p.returncode}): {cmd[1] if len(cmd) > 1 else cmd[0]}")

    log(f"settings: {vars(a)}")
    stamp = Path(ncs[0]).stem.split("_")[4].lower()           # e.g. 20240802t195622
    b = HERE / "aircheck"
    if a.nasa_rfl:
        prefix = CONV / stamp / f"emit{stamp}nasarfl"
        if not Path(f"{prefix}_img.hdr").exists():
            sh([BPY, b / "emit.py", ncs[0], prefix], HERE)
        hdr, run = f"{prefix}_img.hdr", area / "_work" / f"emit{stamp}nasarfl"
    else:
        rad, obs = ncs
        prefix = CONV / stamp / f"emit{stamp}_rdn"
        if not Path(f"{prefix}_img.hdr").exists():
            sh([BPY, b / "emit.py", rad, prefix, "--obs", obs], HERE)
        import netCDF4 as nc
        d = nc.Dataset(rad)
        g = round(float(np.ma.median(d.groups["location"]["elev"][:])) / 1000, 2)
        year = int(stamp[:4]); s = SENSOR_KM
        log(f"emit{stamp}: ground {g:.2f} km (median DEM), sensor {s:.0f} km (top of atmosphere), year {year}")
        tau = TAU / f"g{g:.2f}_s{s:.2f}"
        need = [("tau_swir", ["--gases", "H2O", "CO2", "CH4", "O2", "--wl", "740", "2470"]),
                ("tau_vnir", ["--gases", "H2O", "O2", "--wl", "395", "745"])]
        for sub, args in need:
            dd = tau / sub
            if all((dd / f"tau_{x}.npz").exists() for x in args[1:args.index("--wl")]) and not a.fresh_gas:
                log(f"gas: reusing {dd}"); continue
            sh([DPY, "-W", "ignore", "experiments/playa_gas_tau.py", dd, *args, "--ground", g, "--sensor", s], DUSTRAN)
        out = CUBES / f"emit{stamp}_{Path(area_name).name}" / f"emit{stamp}dustran"
        sh([DPY, "-W", "ignore", "-m", "dustran.batch", f"{prefix}_img.hdr", out, "--obs", f"{prefix}_obs_ort.hdr",
            "--taudirs", f"{tau / 'tau_vnir'},{tau / 'tau_swir'}", "--ground", g, "--sensor", s, "--year", year,
            "--shift", "fit", "--aod", a.aod, "--angstrom", a.angstrom, "--water-max", a.water_max], DUSTRAN)
        # water ceiling check: pixels at the top of the table are clamped, not measured
        import re
        h = open(f"{out}_h2o_img.hdr").read(); gi = lambda k: int(re.search(k + r"\s*=\s*(\d+)", h).group(1))
        w = np.memmap(f"{out}_h2o_img", "<f4", "r", shape=(gi("lines"), 3, gi("samples")))[:, 0]
        w = w[np.isfinite(w) & (w > 0)]; top = float(w.max()); frac = float((w >= top - 1e-3).mean())
        log(f"water ceiling check: scene max {top:.2f} cm, {100 * frac:.2f}% of pixels at that max (table top = {a.water_max:g} x standard)"
            + ("  ** FLAGGED: raise --water-max **" if frac > 0.01 else ""))
        hdr, run = f"{out}_rfl_img.hdr", area / "_work" / f"emit{stamp}dustran"
    sh([BPY, b / "rank.py", hdr, run, "--workers", a.workers], HERE)
    sh([BPY, b / "fingerprint.py", run], HERE)
    sh([BPY, b / "clusters.py", run, "--level", "species"], HERE)   # one map: species24 (ranked species fingerprint)
    sh([BPY, b / "recolor.py", run, "species24"], HERE)              # colour key (config/family_colors.json)
    sh([BPY, b / "signals.py", run], HERE)
    sh([BPY, b / "basemap.py", run], HERE)
    sh([QGIS, b / "publish.py", area], HERE)
    log(f"done: {area}")


if __name__ == "__main__":
    main()
