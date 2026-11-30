"""Collect the netflow outputs of a fiber-assignment run into one table of science targets.

Reads output/fa/<name>/nf_output/v<seed>/<ppc_code>_nf_output.txt (written by scripts/run_fa.py)
and writes

    output/fa/<name>/fa_result_v<seed>.fits     one row per science target of the run
    output/fa/<name>/fa_pointings_v<seed>.dat   fibres per pointing by target class

Columns of fa_result:
    TARGET_ROW  row number in FS2_PFS_Targets.fits
    RA, DEC     position on the sky [deg], i.e. after the rotation of FS2 (common.FIELDS)
    NCOVER      number of pointings (of those run so far) whose field of view contains the target
    ASSIGNED    True if a fibre was assigned to the target
    PPC         index of the observing pointing in data_raw/ppcList.ecsv, -1 if not assigned
    COBRA       cobra (fibre positioner) number, 0 if not assigned

NCOVER uses a hexagon for the field of view (common.in_fov); it does not know about broken
cobras or the gaps between them, so a target with NCOVER >= 1 is not always reachable.
"""
import argparse
from collections import Counter

import numpy as np
from astropy.table import Table

import common

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("name", nargs="?", default=common.DEFAULT_FA_RUN,
                    help="run name, i.e. subdirectory of output/fa/ (default: %(default)s)")
parser.add_argument("--seed", type=int, default=0, help="netflow seed of the run (default: %(default)s)")
args = parser.parse_args()

run_dir = common.FA_DIR / args.name
nf_dir = run_dir / "nf_output" / "v{}".format(args.seed)

targets = Table.read(run_dir / "data_raw/mock_data.fits")
row = np.array(targets["object_id"], dtype=np.int64)
ra, dec = np.array(targets["ra"]), np.array(targets["dec"])
order = np.argsort(row)

ppc = Table.read(run_dir / "data_raw/ppcList.ecsv", format="ascii.ecsv")
assigned_ppc = np.full(row.size, -1, dtype=np.int32)
cobra = np.zeros(row.size, dtype=np.int32)
done = np.zeros(len(ppc), dtype=bool)
summary = []
for i, code in enumerate(ppc["ppc_code"]):
    path = nf_dir / "{}_nf_output.txt".format(code)
    if not path.is_file():
        continue
    done[i] = True
    ids, fibres = np.loadtxt(path, usecols=(0, 1), dtype=str, unpack=True, ndmin=2)
    kinds = Counter(name.split("_")[1] for name in ids)
    science = np.array([name.startswith("_cos_") for name in ids])
    obj = np.array([int(name[5:]) for name in ids[science]], dtype=np.int64)
    idx = order[np.minimum(np.searchsorted(row[order], obj), row.size - 1)]
    if not np.array_equal(row[idx], obj):
        raise ValueError("{}: assigned target not in mock_data.fits".format(path))
    if (assigned_ppc[idx] >= 0).any():
        raise ValueError("{}: target assigned in more than one pointing".format(path))
    assigned_ppc[idx] = i
    cobra[idx] = fibres[science].astype(np.int32)
    summary.append((i, ppc["ppc_ra"][i], ppc["ppc_dec"][i], len(ids), science.sum(), kinds["sky"], kinds["fluxstd"]))

if not done.any():
    raise SystemExit("No netflow output in {}".format(nf_dir))

ncover = common.count_fov_coverage(ra, dec, np.array(ppc["ppc_ra"])[done], np.array(ppc["ppc_dec"])[done])
assigned = assigned_ppc >= 0

# fibre assignment as a function of position in the focal plane, stacked over the pointings
edges, n_free, n_got = common.stack_focal_plane(ra, dec, assigned_ppc, np.flatnonzero(done),
                                               np.array(ppc["ppc_ra"], dtype=np.float64)[done], np.array(ppc["ppc_dec"], dtype=np.float64)[done])
np.savez(common.fa_focal_plane_path(args.name, args.seed), edges=edges, n_free=n_free, n_got=n_got)

result = Table({"TARGET_ROW": row, "RA": ra, "DEC": dec, "NCOVER": ncover, "ASSIGNED": assigned,
                "PPC": assigned_ppc, "COBRA": cobra})
result.meta["FA_RUN"] = args.name
result.meta["FA_SEED"] = args.seed
result.meta["NPOINT"] = (int(done.sum()), "pointings with netflow output")
result.meta["FOVRAD"] = (common.FOV_RADIUS, "[deg] hexagon circumradius used for NCOVER")
outpath = run_dir / "fa_result_v{}.fits".format(args.seed)
result.write(outpath, format="fits", overwrite=True)

summary = np.array(summary, dtype=np.float64)
np.savetxt(run_dir / "fa_pointings_v{}.dat".format(args.seed), summary,
           fmt="%4d %11.6f %10.6f %5d %5d %5d %5d",
           header="index in ppcList, RA, Dec, fibres assigned: all, science, sky, flux standards")

print("Pointings with output: {} of {}".format(done.sum(), len(ppc)))
print("Fibres per pointing (of 2394): all {:.0f}, science {:.0f}, sky {:.0f}, flux standards {:.0f}".format(
    summary[:, 3].mean(), summary[:, 4].mean(), summary[:, 5].mean(), summary[:, 6].mean()))
print("Science targets: {}, assigned: {} ({:.1%})".format(row.size, assigned.sum(), assigned.mean()))
print("  NCOVER   targets  assigned")
for n in range(ncover.max() + 1):
    sel = ncover == n
    if sel.any():
        print("  {:>6d} {:>9d}  {:.1%}".format(n, sel.sum(), assigned[sel].mean()))
print("Chance of a target without a fibre to get one, by pass over it, and its variation across the focal plane ({:.3f} deg cells):".format(edges[1] - edges[0]))
for k in range(len(n_free)):
    inside = n_free[k] >= 200
    if inside.any():
        chance = n_got[k][inside]/n_free[k][inside]
        print("  pass {}{}: {:.3f}; rms {:.3f}, 1st/99th percentile {:.3f}/{:.3f}".format(
            k + 1, "+" if k == len(n_free) - 1 else " ", n_got[k].sum()/n_free[k].sum(), chance.std(), *np.percentile(chance, [1, 99])))
print("Result written to {} and {}".format(outpath, common.fa_focal_plane_path(args.name, args.seed)))
