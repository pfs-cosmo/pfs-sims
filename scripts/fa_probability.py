"""Selection probabilities of the targets from repeated fibre assignment.

netflow adds a random offset to the cost of every target, so runs with different seeds (run_fa.py --seed)
are different, equally valid assignments of the same survey. This script reads the merged results of several
seeds (merge_fa.py --seed) and writes, in output/fa/<name>/:

    fa_probability.fits   one row per science target, in the order of fa_result_v<seed>.fits:
        TARGET_ROW    row in the target catalogue
        NASSIGNED     number of realisations in which the target got a fibre
                      (header: NREAL realisations, SEEDS their seeds)
    fa_reach.npz          where a pointing can give a target a fibre at all, across the focal plane:
        edges         cell edges [deg], offsets east and north of the pointing centre
        n_cover       pairs of a target and a pointing that covers it, per cell
        n_reach       those in which that pointing gave the target a fibre in at least one realisation
        cal_*         calibration of the chance that any covering pointing reaches a position on the fraction
                      of targets that got a fibre at least once (common.reachability)

The frequency NASSIGNED/NREAL estimates the probability of a target to get a fibre, and its inverse is the
individual inverse probability (IIP) weight of a target that has one. Targets that never get a fibre cannot
be restored by a weight; the map of fa_reach.npz gives the random catalogues the chance that a position is
reachable (common.load_reach). make_catalogue.py and make_random.py use both files with --fa.
"""
import argparse

import numpy as np
from astropy.io import fits
from astropy.table import Table

import common

REACH_CELLS = 180       # cells across the field of view for the map of reachable positions (0.008 deg)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("name", nargs="?", default=common.DEFAULT_FA_RUN,
                    help="run name, i.e. subdirectory of output/fa/ (default: %(default)s)")
parser.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="netflow seeds to use (default: all with a merged result)")
args = parser.parse_args()

run_dir = common.FA_DIR / args.name
seeds = args.seeds
if seeds is None:
    seeds = sorted(int(path.stem.split("_v")[1]) for path in run_dir.glob("fa_result_v*.fits"))
if len(seeds) < 2:
    raise SystemExit("Need the merged results of at least two netflow seeds in {}".format(run_dir))

ppc_ra, ppc_dec = common.load_fa_pointings(args.name)
npoint = len(ppc_ra)
row = ra = dec = None
nassigned = None
pairs = []              # (target, pointing) pairs with a fibre, encoded as target*npoint + pointing
for seed in seeds:
    with fits.open(common.fa_result_path(args.name, seed)) as hdulist:
        data, header = hdulist[1].data, hdulist[1].header
        if header["NPOINT"] != npoint:
            raise SystemExit("Seed {} is incomplete: {} of {} pointings.".format(seed, header["NPOINT"], npoint))
        if row is None:
            row, ra, dec = np.array(data["TARGET_ROW"]), np.array(data["RA"], dtype=np.float64), np.array(data["DEC"], dtype=np.float64)
            nassigned = np.zeros(row.size, dtype=np.int16)
        elif not np.array_equal(row, data["TARGET_ROW"]):
            raise SystemExit("Seed {} has other targets than seed {}.".format(seed, seeds[0]))
        ppc = np.array(data["PPC"], dtype=np.int64)
    got = np.flatnonzero(ppc >= 0)
    nassigned[got] += 1
    pairs.append(got*npoint + ppc[got])
    print("seed {:>3d}: {} targets with a fibre ({:.2%})".format(seed, got.size, got.size/row.size), flush=True)
pairs = np.unique(np.concatenate(pairs))

# where a pointing can reach: of the targets in its field of view, those it gave a fibre in at least one realisation
edges = np.linspace(-1.02*common.FOV_RADIUS, 1.02*common.FOV_RADIUS, REACH_CELLS + 1)
n_cover, n_reach = np.zeros((REACH_CELLS, REACH_CELLS)), np.zeros((REACH_CELLS, REACH_CELLS))
for j, idx, xi, eta in common._covered_targets(ra, dec, ppc_ra, ppc_dec, common.FOV_RADIUS):
    code = idx*npoint + j
    where = np.minimum(np.searchsorted(pairs, code), pairs.size - 1)
    reached = pairs[where] == code
    n_cover += np.histogram2d(xi, eta, bins=[edges, edges])[0]
    n_reach += np.histogram2d(xi[reached], eta[reached], bins=[edges, edges])[0]
np.savez(common.fa_reach_path(args.name), edges=edges, n_cover=n_cover, n_reach=n_reach)
# The product over the covering pointings assumes that they reach a position independently, and a pointing that
# rarely sees a target without a fibre may not have shown yet that it can reach it. Calibrate on the targets.
model, ncover = common.expected_completeness(ra, dec, ppc_ra, ppc_dec, *common.load_reach(args.name))
levels, cal_x, cal_y = common.reach_calibration(model, np.minimum(ncover, 3), nassigned > 0)
np.savez(common.fa_reach_path(args.name), edges=edges, n_cover=n_cover, n_reach=n_reach, cal_levels=levels, cal_x=cal_x, cal_y=cal_y)

table = Table({"TARGET_ROW": row, "NASSIGNED": nassigned})
table.meta["FA_RUN"] = args.name
table.meta["NREAL"] = (len(seeds), "netflow realisations")
table.meta["SEEDS"] = " ".join(str(seed) for seed in seeds)
table.write(common.fa_probability_path(args.name), format="fits", overwrite=True)

# summary
nreal = len(seeds)
reach = common.reachability(ra, dec, ppc_ra, ppc_dec, args.name)[0]
print("{} realisations; targets: {}".format(nreal, row.size))
print("  coverage    targets  mean frequency  got a fibre at least once  reachable: maps  calibrated")
for n in range(1, ncover.max() + 1):
    sel = ncover == n
    if sel.any():
        print("  {:>8d} {:>10d}  {:>14.3f}  {:>25.3f}  {:>15.3f}  {:>10.3f}".format(n, sel.sum(), nassigned[sel].mean()/nreal, np.mean(nassigned[sel] > 0),
                                                                              model[sel].mean(), reach[sel].mean()))
inside = n_cover >= 50
print("chance that one pointing can reach a target: mean {:.3f}; over the cells of {:.4f} deg: 1st/50th/99th percentile {:.3f}/{:.3f}/{:.3f}".format(
    n_reach.sum()/n_cover.sum(), edges[1] - edges[0], *np.percentile((n_reach/np.maximum(n_cover, 1.0))[inside], [1, 50, 99])))
print("Written: {} and {}".format(common.fa_probability_path(args.name), common.fa_reach_path(args.name)))
