"""EMIT netCDF -> orthorectified ENVI cube that the rest of the pipeline reads unchanged.

    python aircheck/emit.py EMIT_L2A_RFL_*.nc OUT_PREFIX        # reflectance
    python aircheck/emit.py EMIT_L1B_RAD_*.nc OUT_PREFIX        # radiance (OBS optional, see --obs)
           [--obs EMIT_L1B_OBS_*.nc]

Writes OUT_PREFIX_img (float32, BIL) + .hdr on EMIT's own lat/lon map grid (the granule's GLT and
geotransform, WGS84): wavelength, fwhm, bbl (EMIT good_wavelengths), map info, coordinate system.
Pixels outside the swath and fill values are NaN. With --obs also writes OUT_PREFIX_obs (same grid,
AVIRIS-NG obs_ort layout: float64 BIP, 11 layers, names in the header). Nothing is resampled: each map pixel is the
nearest-neighbour raw pixel the GLT points to.
"""
import argparse
from pathlib import Path
import numpy as np
import netCDF4 as nc

WKT = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
       'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]')


def glt_grid(d):
    g = d.groups["location"]
    gx, gy = np.asarray(g["glt_x"][:]).astype(np.int64), np.asarray(g["glt_y"][:]).astype(np.int64)
    return gx, gy, gx > 0, np.array(d.getncattr("geotransform"), float)


def header(path, lines, samples, bands, gt, extra, dtype=4, il="bil"):
    h = ["ENVI", f"samples = {samples}", f"lines = {lines}", f"bands = {bands}", "header offset = 0",
         "file type = ENVI Standard", f"data type = {dtype}", f"interleave = {il}", "byte order = 0",
         f"map info = {{Geographic Lat/Lon, 1, 1, {float(gt[0])!r}, {float(gt[3])!r}, {float(gt[1])!r}, {float(-gt[5])!r}, WGS-84}}",
         f"coordinate system string = {{{WKT}}}", "data ignore value = nan"] + extra
    Path(str(path) + ".hdr").write_text("\n".join(h) + "\n")


def ortho(raw, gx, gy, v, out_path, block=256):
    """raw (downtrack, crosstrack, bands) -> BIL file on the GLT grid, written in row blocks."""
    L, S = gx.shape
    nb = raw.shape[2]
    mm = np.memmap(out_path, "<f4", "w+", shape=(L, nb, S))
    for r0 in range(0, L, block):
        r1 = min(L, r0 + block)
        o = np.full((r1 - r0, S, nb), np.nan, np.float32)
        vv = v[r0:r1]
        o[vv] = raw[gy[r0:r1][vv] - 1, gx[r0:r1][vv] - 1]
        mm[r0:r1] = o.transpose(0, 2, 1)
    mm.flush(); del mm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nc"); ap.add_argument("out"); ap.add_argument("--obs")
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    d = nc.Dataset(a.nc)
    var = "reflectance" if "reflectance" in d.variables else "radiance"
    sb = d.groups["sensor_band_parameters"]
    wl, fw = np.asarray(sb["wavelengths"][:]), np.asarray(sb["fwhm"][:])
    good = np.asarray(sb["good_wavelengths"][:]) > 0 if "good_wavelengths" in sb.variables else np.ones(len(wl), bool)
    raw = np.asarray(d[var][:].filled(np.nan), np.float32)
    raw[raw <= -9990] = np.nan
    gx, gy, v, gt = glt_grid(d)
    img = Path(str(out) + "_img")
    ortho(raw, gx, gy, v, img); del raw
    f = lambda x: "{" + ", ".join(f"{t:.4f}" for t in x) + "}"
    units = d[var].getncattr("units") if "units" in d[var].ncattrs() else ""
    header(img, *gx.shape, len(wl), gt, [f"wavelength units = Nanometers", f"wavelength = {f(wl)}", f"fwhm = {f(fw)}",
                                        "bbl = {" + ", ".join("1" if x else "0" for x in good) + "}",
                                        f"description = {{EMIT {var} from {Path(a.nc).name}; units {units}}}"])
    print(f"{img}: {gx.shape[0]} x {gx.shape[1]} map px, {len(wl)} bands ({good.sum()} good), {v.sum():,} swath px")
    if a.obs:
        o = nc.Dataset(a.obs)
        ov = o["obs"]; names = list(o.groups["sensor_band_parameters"]["observation_bands"][:])
        raw = np.asarray(ov[:].filled(np.nan), np.float32); raw[raw <= -9990] = np.nan
        gx, gy, v, gt = glt_grid(o)
        # AVIRIS-NG obs_ort layout (float64 BIP, same 11 layers in the same order), -9999 outside the swath
        p = Path(str(out) + "_obs_ort")
        L, S = gx.shape
        mm = np.memmap(p, "<f8", "w+", shape=(L, S, raw.shape[2])); mm[:] = -9999.0
        mm[v] = np.nan_to_num(raw[gy[v] - 1, gx[v] - 1], nan=-9999.0); mm.flush(); del mm
        header(p, L, S, raw.shape[2], gt, ["band names = {" + ", ".join(map(str, names)) + "}"], dtype=5, il="bip")
        print(f"{p}: {len(names)} OBS layers: {', '.join(map(str, names))}")


if __name__ == "__main__":
    main()
