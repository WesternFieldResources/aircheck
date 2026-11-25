"""True-colour basemap for a run (R 640, G 550, B 460 nm, 2-98% stretch) -> RUNDIR/<area>_<flight>_basemap.tif.

    python aircheck/basemap.py RUNDIR

Reads only the three bands from the source cube named in RUNDIR/meta.json; georeferenced
like every other run output. publish.py copies it to <area>_truecolour.tif.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_tif, product
from rank import open_cube, pixel_rows


def main(argv=None):
    run = Path((argv or sys.argv[1:])[0])
    meta = json.loads((run / "meta.json").read_text())
    out = run / product(run, "basemap")
    mm, il, wl, _, _, _ = open_cube(meta["hdr"])
    r0, r1 = meta["rows"]; c0, c1 = meta["cols"]; step = meta.get("step", 1)
    idx = [int(np.argmin(abs(wl - t))) for t in (0.640, 0.550, 0.460)]
    rows = []
    for r in range(r0, r1, step):
        px = pixel_rows(mm, il, r, r + 1)[0][c0:c1:step][:, idx].astype(np.float32)   # (cols, 3)
        rows.append(px)
    a = np.stack(rows) * float(meta.get("scale") or 1.0)                               # (H, W, 3)
    a[(a < -1) | ~np.isfinite(a)] = np.nan
    rgb = np.zeros(a.shape, np.uint8)
    for b in range(3):
        lo, hi = np.nanpercentile(a[..., b], [2, 98])
        rgb[..., b] = np.where(np.isfinite(a[..., b]), np.clip((a[..., b] - lo) / (hi - lo) * 254 + 1, 1, 255), 0)
    write_tif(out, np.moveaxis(rgb, 2, 0), meta, nodata=0, band_names=["red 640", "green 550", "blue 460"])
    print("wrote", out)


if __name__ == "__main__":
    main()
