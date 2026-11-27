"""One command: a newly downloaded AVIRIS Classic radiance -> DUSTRAN reflectance -> bandcheck maps for QGIS.

    python ops/classic_dustran.py DOWNLOAD AREA [--rows R0 R1] [--aod 0.05] [--angstrom 1.2]
                                  [--o3-du DU] [--workers 16] [--fresh-gas] [--selfcal] [--water-iron]

DOWNLOAD  the radiance tarball (fYYMMDDtNNpNNrNN.tar.gz) or its unpacked *rdn_X folder.
AREA      output folder name under the areas folder (aircheck/paths.py) (e.g. cerbat_north_dustran).

Steps, all logged to AREA/_work/pipeline.log:
  1. unpack to <work>/aviris/<flight line>/ (skipped if already there)
  2. scene geometry from the line's own files: median ground elevation (IGM), sensor altitude
     (ephemeris), flight date (name)
  3. line-by-line gas optical depths for exactly that geometry (DUSTRAN experiments/playa_gas_tau.py,
     15-30 min). A previous run is reused only if ground and sensor heights match to 10 m;
     --fresh-gas always recomputes.
  4. DUSTRAN whole-scene correction (dustran.batch): band shift fitted per spectrometer from the
     scene, CO2 for the flight year, dust AOD (default 0.05 at 550 nm, Angstrom 1.2), seam check,
     bad-band list (provider > scene > default). Cube and water map on D:.
     --selfcal: first fit the band table from the scene (dustran.selfcal: offset, slope and width per
     spectrometer from solar, O2, water, CO2 and CH4 lines) and model with it instead of --shift fit.
     --water-iron: refit water per pixel by shape with iron references in the fit (dustran.wateriron).
  4b. station check (dustran.stations): AERONET sites within 200 km, points within +-60 min of the
     overpass; AOD, Angstrom and water vs the run's. Reported in the log and summary, never fed back.
  5. bandcheck: rank, fingerprint, species clusters (recoloured), signals, basemap, publish.
Nothing is tuned by hand; every choice above is a flag with its default printed in the log.
"""
import argparse, json, subprocess, sys, tarfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from aircheck.paths import AREAS, WORK, DUSTRAN, DPY, DUSTRAN_DATA, QGIS   # see aircheck/paths.py
BPY = sys.executable                                                      # bandcheck env
UNPACK = WORK / "aviris"
TAU = DUSTRAN_DATA / "tau"
CUBES = DUSTRAN_DATA / "cubes"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("download"); ap.add_argument("area")
    ap.add_argument("--rows", nargs=2, type=int, help="only rows R0..R1 of the line")
    ap.add_argument("--aod", type=float, default=0.05); ap.add_argument("--angstrom", type=float, default=1.2)
    ap.add_argument("--o3-du", type=float, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--fresh-gas", action="store_true")
    ap.add_argument("--selfcal", action="store_true", help="fit the band table from the scene first")
    ap.add_argument("--water-iron", action="store_true", help="water fit by shape, with iron references")
    ap.add_argument("--water-max", type=float, default=None, help="top of DUSTRAN's water table (x standard)")
    a = ap.parse_args()

    area = AREAS / a.area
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
    # 1. unpack
    src = Path(a.download)
    if src.is_file():
        name = src.name.split(".")[0]
        dest = UNPACK / name
        if not any(dest.glob("*rdn_*")):
            dest.mkdir(parents=True, exist_ok=True)
            log(f"unpacking {src} -> {dest}")
            with tarfile.open(src) as t:
                t.extractall(dest, filter="data")
        rdn = next(dest.glob("*rdn_*"))
    else:
        rdn = src
    line = rdn.name.split("rdn")[0].rstrip("_")

    # 2. geometry
    out = subprocess.run([DPY, "-c", "import json,sys; from dustran.batch import classic_geometry, ClassicReader;"
                          f"g,s=classic_geometry(r'{rdn}'); r=ClassicReader(r'{rdn}');"
                          "print(json.dumps(dict(ground=g, sensor=s, year=r.date.year)))"],
                         cwd=DUSTRAN, capture_output=True, text=True, check=True).stdout
    geo = json.loads(out.strip().splitlines()[-1])
    g, s = round(geo["ground"], 2), round(geo["sensor"], 2)
    log(f"{line}: ground {geo['ground']:.4f} km, sensor {geo['sensor']:.4f} km, year {geo['year']}")

    # 3. gas
    tau = TAU / f"g{g:.2f}_s{s:.2f}"
    need = [("tau_swir", ["--gases", "H2O", "CO2", "CH4", "O2", "--wl", "740", "2470"]),
            ("tau_vnir", ["--gases", "H2O", "O2", "--wl", "395", "745"])]
    for sub, args in need:
        d = tau / sub
        have = all((d / f"tau_{x}.npz").exists() for x in args[1:args.index("--wl")])
        if have and not a.fresh_gas:
            log(f"gas: reusing {d} (same ground and sensor heights)")
            continue
        sh([DPY, "-W", "ignore", "experiments/playa_gas_tau.py", d, *args, "--ground", g, "--sensor", s], DUSTRAN)

    # 4. DUSTRAN
    prefix = CUBES / f"{line}_{Path(a.area).name}" / f"{line}dustran"
    taus = f"{tau / 'tau_vnir'},{tau / 'tau_swir'}"
    cmd = [DPY, "-W", "ignore", "-m", "dustran.batch", rdn, prefix, "--taudirs", taus,
           "--ground", g, "--sensor", s, "--year", geo["year"], "--aod", a.aod, "--angstrom", a.angstrom]
    if a.selfcal:
        cal = prefix.parent / f"{line}_selfcal.json"
        sh([DPY, "-W", "ignore", "-m", "dustran.selfcal", rdn, cal, "--taudirs", taus,
            "--ground", g, "--sensor", s, "--year", geo["year"]], DUSTRAN)
        cmd += ["--selfcal", cal]
    else:
        cmd += ["--shift", "fit"]
    if a.water_iron:
        cmd += ["--water-iron"]
    if a.water_max:
        cmd += ["--water-max", a.water_max]
    if a.o3_du:
        cmd += ["--o3-du", a.o3_du]
    if a.rows:
        cmd += ["--lines", *a.rows]
    sh(cmd, DUSTRAN)
    hdr = f"{prefix}_rfl_img.hdr"

    # 4b. station check: sun photometers near the scene at overpass time (reported, never fed back)
    try:
        sh([DPY, "-W", "ignore", "-m", "dustran.stations", rdn, f"{prefix}_summary.json",
            "--angstrom", a.angstrom], DUSTRAN)
    except SystemExit as e:
        log(f"station check skipped: {e}")

    # 5. bandcheck
    run = area / "_work" / f"{line}dustran"
    b = HERE / "aircheck"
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
