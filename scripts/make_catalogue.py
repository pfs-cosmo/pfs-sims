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
    NZ_FAW       number density of all ELGs at its redshift as a survey can estimate it, i.e. from the galaxies
                 with a fibre alone: their histogram weighted by FA_WEIGHT, divided by the mean FA_COMP of the
                 targets. measure_pk.py --upweight uses it in place of NZ.
If scripts/fa_probability.py has been run on several netflow realisations of the run, the catalogue also gets
    FA_PROB      fraction of the realisations in which the galaxy got a fibre
    FA_IIP       individual inverse probability weight of a galaxy with a fibre: 1/FA_PROB (zero without a fibre)
    FA_REACH     chance that a target at its position can get a fibre at all (common.reachability). Weighted by
                 FA_IIP, the galaxies with a fibre follow all galaxies times FA_REACH.
    NZ_IIP       as NZ_FAW, from the weights FA_IIP and the mean FA_REACH of the targets (measure_pk.py --iip)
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
    region = fa_ncover > 0
    if args.ra_range is not None:
        region &= common.in_ra_range(ra_gal, args.ra_range)
    if args.dec_range is not None:
        region &= (dec_gal > dec_min) & (dec_gal < dec_max)
    # mean expected completeness of the targets of the region, whatever their redshift (known without redshifts)
    fa_comp_mean = fa_comp[region].mean()
    # selection probabilities from repeated fibre assignment (fa_probability.py), if there are any
    fa_prob = None
    if common.fa_probability_path(args.fa).is_file():
        prob = Table.read(common.fa_probability_path(args.fa))
        if not np.array_equal(prob["TARGET_ROW"], rows):
            raise SystemExit("{} lists other targets than the fiber-assignment result.".format(common.fa_probability_path(args.fa)))
        if args.fa_seed not in [int(seed) for seed in str(prob.meta["SEEDS"]).split()]:
            raise SystemExit("The realisation --fa-seed {} is not among those of {}.".format(args.fa_seed, common.fa_probability_path(args.fa)))
        fa_prob, fa_reach = np.zeros(len(data)), np.zeros(len(data))
        fa_prob[rows] = np.array(prob["NASSIGNED"])/prob.meta["NREAL"]
        fa_reach[rows] = common.reachability(np.array(fa["RA"]), np.array(fa["DEC"]), *survey.pointings, args.fa)[0]
        fa_iip = np.where(fa_assigned, 1.0/np.maximum(fa_prob, 1.0/prob.meta["NREAL"]), 0.0)
        fa_reach_mean = fa_reach[region].mean()
        print("Selection probabilities from {} netflow realisations".format(prob.meta["NREAL"]))
    mask = region & (z_gal > zmin) & (z_gal < zmax)
    fa_ncover, fa_assigned, fa_comp, fa_weight = fa_ncover[mask], fa_assigned[mask], fa_comp[mask], fa_weight[mask]
    if fa_prob is not None:
        fa_prob, fa_iip, fa_reach = fa_prob[mask], fa_iip[mask], fa_reach[mask]
ra_gal, dec_gal, z_gal = ra_gal[mask], dec_gal[mask], z_gal[mask]
id_gal = id_gal[mask]
flux_o2 = flux_o2[mask]

# select galaxies based on [OII] flux
elg_sel = common.select_elg(z_gal, flux_o2, logflux_lim_interp)
ra_gal_elg, dec_gal_elg, z_gal_elg = ra_gal[elg_sel], dec_gal[elg_sel], z_gal[elg_sel]
id_gal_elg = id_gal[elg_sel]
if args.fa is not None:
    fa_ncover_elg, fa_assigned_elg, fa_comp_elg, fa_weight_elg = fa_ncover[elg_sel], fa_assigned[elg_sel], fa_comp[elg_sel], fa_weight[elg_sel]
    if fa_prob is not None:
        fa_prob_elg, fa_iip_elg, fa_reach_elg = fa_prob[elg_sel], fa_iip[elg_sel], fa_reach[elg_sel]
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
    # density of all ELGs from the galaxies with a fibre alone: their weights add up to the FA_COMP of all ELGs
    nz_faw, _ = np.histogram(z_gal_elg[fa_assigned_elg], bins=zbins, weights=fa_weight_elg[fa_assigned_elg])
    nz_faw = nz_faw/fa_comp_mean/dV
    catalog_table['NZ_FAW'] = splev(z_gal_elg, splrep(zcent, nz_faw)).astype(np.float32)
    print("Number density from the weighted galaxies with a fibre / from all ELGs: mean {:.4f}, range {:.3f}-{:.3f} over the redshift bins "
          "(mean FA_COMP of the targets {:.4f}, of the ELGs {:.4f})".format(nz_faw.sum()/nz_elg.sum(), (nz_faw[nz_elg > 0]/nz_elg[nz_elg > 0]).min(), (nz_faw[nz_elg > 0]/nz_elg[nz_elg > 0]).max(),
                                                                         fa_comp_mean, fa_comp_elg.mean()))
    if fa_prob is not None:
        nz_iip, _ = np.histogram(z_gal_elg[fa_assigned_elg], bins=zbins, weights=fa_iip_elg[fa_assigned_elg])
        nz_iip = nz_iip/fa_reach_mean/dV
        catalog_table['FA_PROB'] = fa_prob_elg.astype(np.float32)
        catalog_table['FA_IIP'] = fa_iip_elg.astype(np.float32)
        catalog_table['FA_REACH'] = fa_reach_elg.astype(np.float32)
        catalog_table['NZ_IIP'] = splev(z_gal_elg, splrep(zcent, nz_iip)).astype(np.float32)
        w = fa_iip_elg[fa_assigned_elg]
        print("Inverse-probability weights of the ELGs with a fibre: sum / number of ELGs that got a fibre at least once = {:.4f}, "
              "sum / sum of FA_REACH of all ELGs = {:.4f}, <w^2>/<w>^2 = {:.3f}, range {:.2f}-{:.2f}".format(
                  w.sum()/np.sum(fa_prob_elg > 0), w.sum()/fa_reach_elg.sum(), np.mean(w**2)/np.mean(w)**2, w.min(), w.max()))
        print("Number density from the galaxies with a fibre and these weights / from all ELGs: mean {:.4f}, range {:.3f}-{:.3f} over the redshift bins "
              "(mean FA_REACH of the targets {:.4f}, of the ELGs {:.4f})".format(nz_iip.sum()/nz_elg.sum(), (nz_iip[nz_elg > 0]/nz_elg[nz_elg > 0]).min(),
                                                                              (nz_iip[nz_elg > 0]/nz_elg[nz_elg > 0]).max(), fa_reach_mean, fa_reach_elg.mean()))
    print("Targets with a fibre: {} of {} ({:.1%})".format(fa_assigned.sum(), fa_assigned.size, fa_assigned.mean()))
    print("ELGs with a fibre: {} of {} ({:.1%})".format(fa_assigned_elg.sum(), fa_assigned_elg.size, fa_assigned_elg.mean()))
    print("Weights of the ELGs with a fibre: sum / sum of FA_COMP of all ELGs = {:.4f}, <w^2>/<w>^2 = {:.3f}, range {:.2f}-{:.2f}".format(
        fa_weight_elg.sum()/fa_comp_elg.sum(), np.mean(fa_weight_elg[fa_assigned_elg]**2)/np.mean(fa_weight_elg[fa_assigned_elg])**2,
        fa_weight_elg[fa_assigned_elg].min(), fa_weight_elg.max()))

outpath = common.catalogue_path(args.cutout)
outpath.parent.mkdir(parents=True, exist_ok=True)
catalog_table.write(outpath, format='fits', overwrite=True)
print("Catalogue written to {}".format(outpath))
