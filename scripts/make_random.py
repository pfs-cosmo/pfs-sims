"""Generate random catalogues for the mock ELG catalogue of a cutout.

Angular positions are uniform over the footprint; redshifts (and n(z)) are
resampled from the ELG catalogue. Output:
<FS2_DIR>/<cutout>/FS2_PFS_random_XX.fits with columns RA, DEC, Z, NZ.

The footprint options (--ra-range, --dec-range, --footprint, --fa) must be those given to
make_catalogue.py. The randoms follow all ELGs of the catalogue, not the fibre-assigned ones;
with --fa they also get the columns NZ_FA (number density of the assigned ELGs at their redshift),
FA_NCOVER (number of pointings covering them) and FA_COMP (chance of a target at their position to
get a fibre, as fixed by the pointings alone: from the stacked focal-plane maps written by
merge_fa.py), from which scripts/measure_pk.py --assigned derives the weights that make them follow
the assigned sample.

Z and NZ come from all ELGs, which a survey does not have. With --fa the randoms therefore get a second
set, Z_FAW and NZ_FAW, built from the galaxies with a fibre alone: the redshift of a galaxy with a fibre
drawn with a probability proportional to its weight FA_WEIGHT, and the density NZ_FAW of the catalogue at
that redshift. scripts/measure_pk.py --upweight uses these. If the catalogue has inverse-probability weights
(FA_IIP, from scripts/fa_probability.py), the randoms get the same with those weights, Z_IIP and NZ_IIP, and
FA_REACH, the chance that a target at their position can get a fibre at all (scripts/measure_pk.py --iip).
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.io import fits

import common


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--cutout", default=common.DEFAULT_CUTOUT,
                    help="subdirectory of FS2_DIR with the ELG catalogue (default: %(default)s)")
parser.add_argument("--nreal", type=int, default=50, help="number of random catalogues (default: %(default)s)")
parser.add_argument("--seed", type=int, default=75014, help="default: %(default)s")
parser.add_argument("--ra-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                    help="RA range in deg (default: {} {}; no cut with --footprint or --fa)".format(*common.RA_RANGE))
parser.add_argument("--dec-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                    help="Dec range in deg (default: {} {}; no cut with --footprint or --fa)".format(*common.DEC_RANGE))
parser.add_argument("--footprint", nargs="?", type=Path, metavar="PATH", default=None, const=common.FOOTPRINT_FILE,
                    help="only inside this HEALPix footprint map (default path: data/fdfc_hp_window.fits)")
parser.add_argument("--fa", nargs="?", metavar="RUN", default=None, const=common.DEFAULT_FA_RUN,
                    help="fiber-assignment run in output/fa/ (default run: {}): only inside the footprint and the "
                         "field of view of at least one pointing".format(common.DEFAULT_FA_RUN))
parser.add_argument("--fa-seed", type=int, default=0, help="netflow seed of the fiber-assignment run (default: %(default)s)")
args = parser.parse_args()

# survey region on the sky, or None for a rectangular cutout in FS2 coordinates
survey = common.make_survey(args.ra_range, args.dec_range, args.footprint, args.fa)
ra_min, ra_max = args.ra_range or common.RA_RANGE
dec_min, dec_max = args.dec_range or common.DEC_RANGE

# stacked focal-plane maps of the fiber-assignment run (written by merge_fa.py)
focal_plane = common.load_focal_plane(args.fa, args.fa_seed) if survey is not None and survey.pointings is not None else None

np.random.seed(args.seed)

hdulist = fits.open(common.catalogue_path(args.cutout))
data = hdulist[1].data
z = data['Z']
nz = data['NZ']
nz_fa = data['NZ_FA'] if 'NZ_FA' in data.names else None
# galaxies with a fibre and their weights, for the redshifts that a survey can give its randoms
weighted = 'FA_WEIGHT' in data.names and 'NZ_FAW' in data.names
if weighted:
    fibre = np.flatnonzero(data['FA_ASSIGNED'])
    z_fibre, nz_faw_fibre = np.array(data['Z'][fibre]), np.array(data['NZ_FAW'][fibre])
    cumulative = np.cumsum(np.array(data['FA_WEIGHT'][fibre], dtype=np.float64))
iip = weighted and 'FA_IIP' in data.names and 'NZ_IIP' in data.names
if iip:
    nz_iip_fibre = np.array(data['NZ_IIP'][fibre])
    cumulative_iip = np.cumsum(np.array(data['FA_IIP'][fibre], dtype=np.float64))
Nrand = z.size
print("Total number of galaxies in the catalogue: {}".format(Nrand))
hdulist.close()

for ireal in range(args.nreal):
    print("ireal = ", ireal)
    idx = np.random.randint(low=0, high=Nrand, size=Nrand)
    z_rand = z[idx]
    nz_rand = nz[idx]
    if survey is None:
        dec_rand = np.arcsin(np.random.uniform(np.sin(np.radians(dec_min)), np.sin(np.radians(dec_max)), Nrand))
        dec_rand = np.degrees(dec_rand)
        ra_rand = np.random.uniform(ra_min, ra_max, Nrand)
    else:
        ra_rand, dec_rand = survey.uniform(Nrand)

    catalog_table = Table({'RA': ra_rand.astype(np.float32),
                           'DEC': dec_rand.astype(np.float32),
                           'Z': z_rand.astype(np.float32),
                           'NZ': nz_rand.astype(np.float32)})
    if survey is not None and survey.pointings is not None:
        if nz_fa is not None:
            catalog_table['NZ_FA'] = nz_fa[idx].astype(np.float32)
        # from the stored (single precision) positions, as measure_pk.py will see them
        comp, ncover = common.expected_completeness(catalog_table['RA'].astype(np.float64), catalog_table['DEC'].astype(np.float64),
                                                    *survey.pointings, *focal_plane)
        catalog_table['FA_NCOVER'] = ncover
        catalog_table['FA_COMP'] = comp.astype(np.float32)
        if weighted:
            # own stream of random numbers, so that the columns above do not depend on whether this is drawn
            rng = np.random.default_rng([args.seed, ireal])
            pick = np.minimum(np.searchsorted(cumulative, rng.random(Nrand)*cumulative[-1], side='right'), len(fibre) - 1)
            catalog_table['Z_FAW'] = z_fibre[pick].astype(np.float32)
            catalog_table['NZ_FAW'] = nz_faw_fibre[pick].astype(np.float32)
        if iip:
            rng = np.random.default_rng([args.seed, ireal, 1])
            pick = np.minimum(np.searchsorted(cumulative_iip, rng.random(Nrand)*cumulative_iip[-1], side='right'), len(fibre) - 1)
            catalog_table['Z_IIP'] = z_fibre[pick].astype(np.float32)
            catalog_table['NZ_IIP'] = nz_iip_fibre[pick].astype(np.float32)
            catalog_table['FA_REACH'] = common.reachability(catalog_table['RA'].astype(np.float64), catalog_table['DEC'].astype(np.float64),
                                                            *survey.pointings, args.fa)[0].astype(np.float32)

    # Save to FITS
    catalog_table.write(common.random_path(args.cutout, ireal), format='fits', overwrite=True)
