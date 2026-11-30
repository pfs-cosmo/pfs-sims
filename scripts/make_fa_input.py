"""Prepare the inputs of a PFS fiber-assignment (netflow) run on the FS2 targets.

The survey footprint is the HSC full-depth full-colour window (data/fdfc_hp_window.fits),
observed with the real pointings of the PFS cosmology survey (ppcList.ecsv of pfs_co_fa_mock).
The FS2 galaxies are rotated on the sky to lie under the PFS fields (common.FIELDS); from here
on all positions are sky positions. The script writes, under output/fa/<name>/,

    data_raw/mock_data.fits            science targets (object_id, ra, dec, status)
    data_raw/ppcList.ecsv              the pointings of the run
    data_proc/sky_targets.fits         mock sky positions
    data_proc/fluxstd_targets.fits     mock flux standards
    config.yaml                        netflow configuration, derived from config_mock.yaml

and scripts/run_fa.py then runs the assignment.

Pointings. A pointing is used if its field of view overlaps the footprint and lies entirely
where FS2 galaxies have been placed, so that no pointing sees an edge of the simulation.
With the placements of common.FIELDS this holds for every pointing of the spring and autumn
fields. The spring field is covered by two rotations that join at RA = 217; a field of view
across the join has galaxies of both.

Science targets are all rows of FS2_PFS_Targets.fits inside the footprint, not only the ELGs:
fibres are assigned before the [OII] flux is known. object_id is the row number in
FS2_PFS_Targets.fits (galaxy_id is not unique).

Calibration targets. Sky positions are uniform random points with surface density
--sky-density; flux standards are uniform random points whose density follows the real one
as a function of RA (data/fluxstd_density.dat). Both cover every field of view of the run,
also outside the footprint.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits
from astropy.table import Table

import common

# pixels of the footprint map this far beyond a field of view are still treated as near a pointing
NEAR_MARGIN = 0.06

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--name", default=common.DEFAULT_FA_RUN,
                    help="run name, i.e. subdirectory of output/fa/ (default: %(default)s)")
parser.add_argument("--footprint", type=Path, default=common.FOOTPRINT_FILE,
                    help="HEALPix map of the survey footprint (default: %(default)s)")
parser.add_argument("--ppc-list", type=Path,
                    default=common.REPO_DIR / "pfs_co_fa_mock/mock/data_raw/ppcList.ecsv",
                    help="pointing list (default: %(default)s)")
parser.add_argument("--config-template", type=Path,
                    default=common.REPO_DIR / "pfs_co_fa_mock/mock/config/config_mock.yaml",
                    help="netflow configuration to start from (default: %(default)s)")
parser.add_argument("--pfs-dir", type=Path, default=common.REPO_DIR / "Subaru-PFS",
                    help="directory with the pfs_utils and pfs_instdata clones (default: %(default)s)")
parser.add_argument("--fields", nargs="+", choices=list(common.FIELDS), default=list(common.FIELDS),
                    help="fields to observe (default: %(default)s)")
parser.add_argument("--ra-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                    help="only use pointings with centres in this RA range, e.g. for a test; "
                         "MIN > MAX for a range through RA = 0 (default: all)")
parser.add_argument("--sky-density", type=float, default=10000.0,
                    help="surface density of mock sky positions [deg^-2] (default: %(default)s)")
parser.add_argument("--fluxstd-density", default=str(common.DATA_DIR / "fluxstd_density.dat"),
                    help="surface density of mock flux standards [deg^-2]: a number, or a table of "
                         "RA and density (default: %(default)s)")
parser.add_argument("--seed", type=int, default=2394, help="seed of the calibration targets (default: %(default)s)")
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
run_dir = common.FA_DIR / args.name
(run_dir / "data_raw").mkdir(parents=True, exist_ok=True)
(run_dir / "data_proc").mkdir(exist_ok=True)

# ---------------------------------------------------------------- footprint and pointings
footprint = common.Footprint(args.footprint)
survey = common.Survey(footprint)

ppc = Table.read(args.ppc_list, format="ascii.ecsv")
ppc_ra, ppc_dec = np.array(ppc["ppc_ra"]) % 360.0, np.array(ppc["ppc_dec"])
keep = np.zeros(len(ppc), dtype=bool)
for field in args.fields:
    in_field = common.in_field(ppc_ra, ppc_dec, field)
    if args.ra_range is not None:
        in_field &= common.in_ra_range(ppc_ra, args.ra_range)
    # the whole field of view, with the margin of the target selection, must have FS2 galaxies
    idx = np.flatnonzero(in_field)
    complete = common.disc_in_placed_octant(ppc_ra[idx], ppc_dec[idx], common.FOV_RADIUS + NEAR_MARGIN)
    overlap = np.array([footprint.mask[footprint.discs(ppc_ra[i], ppc_dec[i], common.FOV_RADIUS)].any() for i in idx], dtype=bool)
    keep[idx] = complete & overlap
    print("{}: {} pointings, {} left out because FS2 does not cover them, {} outside the footprint".format(
        field, (complete & overlap).sum(), (~complete & overlap).sum(), (~overlap).sum()))
ppc = ppc[keep]
ppc_ra, ppc_dec = ppc_ra[keep], ppc_dec[keep]
if len(ppc) == 0:
    raise SystemExit("No pointing selected.")
ppc.write(run_dir / "data_raw/ppcList.ecsv", format="ascii.ecsv", overwrite=True)

# pixels close enough to a pointing to matter: a little more than the field of view
near = footprint.discs(ppc_ra, ppc_dec, common.FOV_RADIUS + NEAR_MARGIN)
print("Footprint within reach of these pointings: {:.1f} deg^2".format((footprint.mask & near).sum()*footprint.pixel_area))

# ---------------------------------------------------------------- science targets
with fits.open(common.FS2_DIR / common.TARGETS_NAME, memmap=True) as hdulist:
    ra_fs2 = np.array(hdulist[1].data["ra_gal"], dtype=np.float64)
    dec_fs2 = np.array(hdulist[1].data["dec_gal"], dtype=np.float64)
ras, decs, inside = survey.from_fs2(ra_fs2, dec_fs2)
ids = np.flatnonzero(inside)
ids = ids[near[footprint.pixels(ras[ids], decs[ids])]]
ras, decs = ras[ids], decs[ids]

Table({"object_id": ids.astype(np.int64), "ra": ras, "dec": decs, "status": np.zeros(ids.size, dtype=np.int32)}).write(
    run_dir / "data_raw/mock_data.fits", format="fits", overwrite=True)
print("Science targets: {} ({:.0f} per deg^2)".format(ids.size, ids.size/((footprint.mask & near).sum()*footprint.pixel_area)))


# ---------------------------------------------------------------- calibration targets
def uniform_points(density):
    """Uniform random points of the given surface density [deg^-2] in the pixels near a pointing."""
    return footprint.sample(rng.poisson(density*near.sum()*footprint.pixel_area), pixels=near, rng=rng)


def write_calibration(ra, dec, prefix, filename):
    exptime = float(config["exptime"])
    Table({"ID": np.array(["_{}_{}".format(prefix, i) for i in range(ra.size)]),
           "R.A.": ra, "Dec.": dec,
           "Exposure Time": np.full(ra.size, exptime),
           "stage": np.zeros(ra.size, dtype=np.int32)}).write(run_dir / "data_proc" / filename, format="fits", overwrite=True)


with open(args.config_template) as f:
    config = yaml.safe_load(f)

ra_sky, dec_sky = uniform_points(args.sky_density)
write_calibration(ra_sky, dec_sky, "sky", "sky_targets.fits")
print("Sky positions: {} ({:.0f} per deg^2)".format(ra_sky.size, args.sky_density))

try:
    density_max = float(args.fluxstd_density)
    ra_std, dec_std = uniform_points(density_max)
except ValueError:
    table = np.loadtxt(args.fluxstd_density)
    density_max = table[:, 1].max()
    ra_std, dec_std = uniform_points(density_max)
    thin = rng.uniform(size=ra_std.size) < np.interp(ra_std, table[:, 0], table[:, 1], period=360.0)/density_max
    ra_std, dec_std = ra_std[thin], dec_std[thin]
write_calibration(ra_std, dec_std, "fluxstd", "fluxstd_targets.fits")
print("Flux standards: {} ({:.0f} per deg^2 on average)".format(
    ra_std.size, ra_std.size/(near.sum()*footprint.pixel_area)))

# ---------------------------------------------------------------- configuration
config.update({
    "run_name": args.name,
    "work_dir": "./",
    "ssp_co_targets_file": "./data_raw/mock_data.fits",
    "data_proc_dir": "./data_proc/",
    "output_dir": "./",
    "output_dir_fig": "./figures/",
    "nf_output_dir": "./nf_output/",
    # the box only has to contain all targets; the pointings are already selected. The core code
    # moves RA > 300 (pointings, science targets in its plot) or > 330 (targets) to negative values.
    "ra_range": [-61.0, 331.0],
    "dec_range": [float(np.floor(decs.min() - 1.0)), float(np.ceil(decs.max() + 1.0))],
    "npstart": 0,
    "npointings": None,
    # the order of the files must match prefix_list and calibration_list
    "nf_input_files": {"cos_file": "./data_proc/cosmology_targets.fits",
                       "fluxstd_file": "./data_proc/fluxstd_targets.fits",
                       "sky_file": "./data_proc/sky_targets.fits"},
    "prefix_list": ["sci", "cal", "sky"],
    "calibration_list": [False, True, True],
})
config["pointings_config"]["ppc_file"] = "./data_raw/ppcList.ecsv"
config["bench_config"].update({
    "cobra_coach_dir": "./cobra_coach_temp/",
    "fiberids_path": str(args.pfs_dir / "pfs_utils/data/fiberids") + "/",
    "pfs_instdata_path": str(args.pfs_dir / "pfs_instdata") + "/",
})
with open(run_dir / "config.yaml", "w") as f:
    f.write("# Written by scripts/make_fa_input.py from {}\n".format(args.config_template))
    f.write("# footprint: {}; fields: {}; sky density: {} deg^-2; flux standards: {}; seed: {}\n".format(
        args.footprint, ", ".join("{} {}".format(name, common.FIELDS[name]) for name in args.fields),
        args.sky_density, args.fluxstd_density, args.seed))
    yaml.safe_dump(config, f, sort_keys=False)
print("Inputs written to {}".format(run_dir))
