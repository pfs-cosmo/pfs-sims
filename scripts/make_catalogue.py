"""Select PFS [OII] ELGs from the FS2 target catalogue and write the mock ELG catalogue.

Galaxies inside the footprint and redshift range whose [OII] flux exceeds the
PFS flux limit (data/sensitivity/sensitivity.dat) are kept. Output:
<FS2_DIR>/<cutout>/FS2_PFS_ELG_catalogue.fits with columns RA, DEC, Z, NZ, ID.

By default the footprint is a rectangle in the (RA, Dec) of FS2. With --footprint it is a
HEALPix map of the PFS survey: the FS2 galaxies are then rotated on the sky to lie under the PFS
fields (common.FIELDS), RA and DEC of the catalogue are these sky positions, and --ra-range and
--dec-range refer to them. --fa also cuts to the fields of view of a fiber-assignment run; the
catalogue still holds all ELGs of the region and gets these columns:
    FA_ASSIGNED  True if netflow assigned a fibre to the galaxy
    FA_NCOVER    number of pointings whose field of view contains it
    FA_COMP      chance to get a fibre as fixed by the pointings alone: from its position in the focal plane of
                 each of those pointings and the stacked focal-plane maps of the run (gaps, dead positions)
    FA_WEIGHT    weight with which a galaxy with a fibre represents the targets without one (zero without a fibre):
                 its FA_COMP plus a share of the FA_COMP of the targets without a fibre around it
                 (common.fa_weights). Weighted this way, the galaxies with a fibre follow all galaxies times
                 FA_COMP, also where the density of targets lowered the chance to get a fibre.
    NZ_FA        number density of the assigned ELGs at its redshift (NZ is that of all ELGs)
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.io import fits
from scipy.interpolate import splev, splrep

import common


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--cutout", default=common.DEFAULT_CUTOUT,
                    help="output subdirectory of FS2_DIR (default: %(default)s)")
parser.add_argument("--no-rsd", action="store_true",
                    help="use true redshifts instead of observed (RSD) redshifts")
parser.add_argument("--flux-model", default="model3",
                    help="[OII] flux model, i.e. column logf_o2_<model>_ext (default: %(default)s)")
parser.add_argument("--ra-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                    help="RA range in deg (default: {} {}; no cut with --footprint or --fa, where MIN > MAX "
                         "means a range through RA = 0)".format(*common.RA_RANGE))
parser.add_argument("--dec-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                    help="Dec range in deg (default: {} {}; no cut with --footprint or --fa)".format(*common.DEC_RANGE))
parser.add_argument("--footprint", nargs="?", type=Path, metavar="PATH", default=None, const=common.FOOTPRINT_FILE,
                    help="place FS2 on the PFS fields and keep the galaxies inside this HEALPix footprint map "
                         "(default path: data/fdfc_hp_window.fits)")
parser.add_argument("--fa", nargs="?", metavar="RUN", default=None, const=common.DEFAULT_FA_RUN,
                    help="fiber-assignment run in output/fa/ (default run: {}): keep only galaxies inside the footprint "
                         "and the field of view of at least one pointing, and add the FA columns".format(common.DEFAULT_FA_RUN))
parser.add_argument("--fa-seed", type=int, default=0, help="netflow seed of the fiber-assignment run (default: %(default)s)")
parser.add_argument("--fa-weight-neighbours", type=int, default=common.FA_WEIGHT_NEIGHBOURS,
                    help="number of nearest targets with a fibre that share a target without one in FA_WEIGHT (default: %(default)s)")
parser.add_argument("--zmin", type=float, default=common.ZMIN, help="default: %(default)s")
parser.add_argument("--zmax", type=float, default=common.ZMAX, help="default: %(default)s")
parser.add_argument("--nzbins", type=int, default=50,
                    help="number of redshift bins for the number density (default: %(default)s)")
parser.add_argument("--save-nz", nargs="?", metavar="PATH", default=None,
                    const=common.DATA_DIR / "number_density_{model}.dat",
                    help="also save the number density table (default path: data/number_density_<model>.dat)")
args = parser.parse_args()

# survey region on the sky, or None for a rectangular cutout in FS2 coordinates
survey = common.make_survey(args.ra_range, args.dec_range, args.footprint, args.fa)
ra_min, ra_max = args.ra_range or common.RA_RANGE
dec_min, dec_max = args.dec_range or common.DEC_RANGE
zmin, zmax = args.zmin, args.zmax

# load sensitivity curve and configure spline
logflux_lim_interp = common.load_flux_limit()

# redshift bins for number density
zbins = np.linspace(zmin, zmax, args.nzbins+1)
zcent = 0.5*(zbins[1:] + zbins[:-1])

# compute comoving volume for each redshift bin
fsky = common.footprint_fsky((ra_min, ra_max), (dec_min, dec_max)) if survey is None else survey.fsky()
print("Footprint area: {:.2f} deg^2".format(fsky*4.0*np.pi*np.degrees(1.0)**2))
dV = common.shell_volumes(zbins, fsky=fsky)

# Load parent catalogue and select [OII] ELGs
hdulist = fits.open(common.FS2_DIR / common.TARGETS_NAME)
data = hdulist[1].data
ra_gal, dec_gal = data["ra_gal"], data["dec_gal"]
id_gal = data["halo_id"]
if args.no_rsd:
    z_gal = data["true_redshift_gal"]
else:
    z_gal = data["observed_redshift_gal"]
flux_o2 = data["logf_o2_{}_ext".format(args.flux_model)]

# select galaxies within the specified RA, Dec, and redshift ranges
if survey is None:
    mask = (ra_gal > ra_min) & (ra_gal < ra_max) & (dec_gal > dec_min) & (dec_gal < dec_max) & (z_gal > zmin) & (z_gal < zmax)
elif args.fa is None:
    ra_gal, dec_gal, mask = survey.from_fs2(ra_gal, dec_gal)
    mask &= (z_gal > zmin) & (z_gal < zmax)
else:
    # the fiber-assignment result lists the targets of the run by their row in the target catalogue
    fa = Table.read(common.fa_result_path(args.fa, args.fa_seed))
    if fa.meta["NPOINT"] != survey.pointings[0].size:
        raise SystemExit("Fiber-assignment run {} is incomplete: {} of {} pointings done.".format(
            args.fa, fa.meta["NPOINT"], survey.pointings[0].size))
    # its targets are all FS2 galaxies in the footprint near a pointing, with their sky positions
    rows = np.array(fa["TARGET_ROW"])
    ra_gal, dec_gal = np.zeros(len(data)), np.zeros(len(data))
    fa_ncover = np.zeros(len(data), dtype=np.int16)
    fa_assigned = np.zeros(len(data), dtype=bool)
    ra_gal[rows], dec_gal[rows] = fa["RA"], fa["DEC"]
    fa_ncover[rows], fa_assigned[rows] = fa["NCOVER"], fa["ASSIGNED"]
    # chance of each target to get a fibre from the pointings alone (focal-plane positions in the pointings that cover it)
    fa_comp = np.zeros(len(data))
    fa_comp[rows] = common.expected_completeness(np.array(fa["RA"]), np.array(fa["DEC"]), *survey.pointings,
                                                 *common.load_focal_plane(args.fa, args.fa_seed))[0]
    # weights that let the targets with a fibre stand for all targets that competed for the fibres (any redshift)
    covered = np.array(fa["NCOVER"]) > 0
    fa_weight = np.zeros(len(data))
    fa_weight[rows[covered]] = common.fa_weights(np.array(fa["RA"])[covered], np.array(fa["DEC"])[covered],
                                                 np.array(fa["ASSIGNED"])[covered], fa_comp[rows[covered]],
                                                 neighbours=args.fa_weight_neighbours)
    mask = (fa_ncover > 0) & (z_gal > zmin) & (z_gal < zmax)
    if args.ra_range is not None:
        mask &= common.in_ra_range(ra_gal, args.ra_range)
    if args.dec_range is not None:
        mask &= (dec_gal > dec_min) & (dec_gal < dec_max)
    fa_ncover, fa_assigned, fa_comp, fa_weight = fa_ncover[mask], fa_assigned[mask], fa_comp[mask], fa_weight[mask]
ra_gal, dec_gal, z_gal = ra_gal[mask], dec_gal[mask], z_gal[mask]
id_gal = id_gal[mask]
flux_o2 = flux_o2[mask]

# select galaxies based on [OII] flux
elg_sel = common.select_elg(z_gal, flux_o2, logflux_lim_interp)
ra_gal_elg, dec_gal_elg, z_gal_elg = ra_gal[elg_sel], dec_gal[elg_sel], z_gal[elg_sel]
id_gal_elg = id_gal[elg_sel]
if args.fa is not None:
    fa_ncover_elg, fa_assigned_elg, fa_comp_elg, fa_weight_elg = fa_ncover[elg_sel], fa_assigned[elg_sel], fa_comp[elg_sel], fa_weight[elg_sel]
hdulist.close()

# compute number density
nz_target, _ = np.histogram(z_gal, bins=zbins)
nz_elg, _ = np.histogram(z_gal_elg, bins=zbins)

print("Total number of galaxies: {}".format(nz_target.sum()))
print("Total number of ELGs: {}".format(nz_elg.sum()))

nz_target = nz_target/dV
nz_elg = nz_elg/dV

# save number density to file
if args.save_nz is not None:
    nz_path = str(args.save_nz).format(model=args.flux_model)
    np.savetxt(nz_path,
               np.column_stack((zcent, nz_elg, nz_target, zbins[:-1], zbins[1:])),
               fmt="%.6f %.6e %.6e %.6f %.6f")
    print("Number density saved to {}".format(nz_path))

# create catalogue table
nz_spl_interp = splrep(zcent, nz_elg)
nz_gal_elg = splev(z_gal_elg, nz_spl_interp)
catalog_table = Table({'RA': ra_gal_elg.astype(np.float32),
                       'DEC': dec_gal_elg.astype(np.float32),
                       'Z': z_gal_elg.astype(np.float32),
                       'NZ': nz_gal_elg.astype(np.float32),
                       'ID': id_gal_elg.astype(np.int64)})

if args.fa is not None:
    nz_fa, _ = np.histogram(z_gal_elg[fa_assigned_elg], bins=zbins)
    catalog_table['FA_ASSIGNED'] = fa_assigned_elg
    catalog_table['FA_NCOVER'] = fa_ncover_elg
    catalog_table['FA_COMP'] = fa_comp_elg.astype(np.float32)
    catalog_table['FA_WEIGHT'] = fa_weight_elg.astype(np.float32)
    catalog_table['NZ_FA'] = splev(z_gal_elg, splrep(zcent, nz_fa/dV)).astype(np.float32)
    print("Targets with a fibre: {} of {} ({:.1%})".format(fa_assigned.sum(), fa_assigned.size, fa_assigned.mean()))
    print("ELGs with a fibre: {} of {} ({:.1%})".format(fa_assigned_elg.sum(), fa_assigned_elg.size, fa_assigned_elg.mean()))
    print("Weights of the ELGs with a fibre: sum / sum of FA_COMP of all ELGs = {:.4f}, <w^2>/<w>^2 = {:.3f}, range {:.2f}-{:.2f}".format(
        fa_weight_elg.sum()/fa_comp_elg.sum(), np.mean(fa_weight_elg[fa_assigned_elg]**2)/np.mean(fa_weight_elg[fa_assigned_elg])**2,
        fa_weight_elg[fa_assigned_elg].min(), fa_weight_elg.max()))

outpath = common.catalogue_path(args.cutout)
outpath.parent.mkdir(parents=True, exist_ok=True)
catalog_table.write(outpath, format='fits', overwrite=True)
print("Catalogue written to {}".format(outpath))
