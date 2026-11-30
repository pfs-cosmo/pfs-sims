"""Measure the correlation function multipoles of the mock ELGs in one redshift bin.

Output: output/<cutout>/xi_ell_<zmin>-<zmax>.dat with columns s, xi_0, xi_2, xi_4.
"""
import argparse
import os

import numpy as np

import common


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("zbin", type=int, choices=range(len(common.ZBINS)),
                    help="index of the redshift bin: " + ", ".join("{}: {}-{}".format(i, lo, hi) for i, (lo, hi) in enumerate(common.ZBINS)))
parser.add_argument("--cutout", default=common.DEFAULT_CUTOUT,
                    help="subdirectory of FS2_DIR with the catalogue and randoms (default: %(default)s)")
parser.add_argument("--nrand", type=int, default=30, help="number of random catalogues to use (default: %(default)s)")
parser.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)),
                    help="default: $OMP_NUM_THREADS, or 4 if unset")
args = parser.parse_args()

from pycorr import TwoPointCorrelationFunction, setup_logging

# To activate logging
setup_logging()

zmin, zmax = common.ZBINS[args.zbin]
output_name = common.output_dir(args.cutout, create=True) / "xi_ell_{}-{}.dat".format(zmin, zmax)

pos_data = common.load_positions(common.catalogue_path(args.cutout), zmin, zmax)
print(pos_data.shape)

pos_rand = []
for ireal in range(args.nrand):
    print("Processing random {:02d}...".format(ireal), flush=True)
    pos_rand.append(common.load_positions(common.random_path(args.cutout, ireal), zmin, zmax))
pos_rand = np.concatenate(pos_rand, axis=0)
print(pos_rand.shape)

edges = (np.linspace(0.0, 200.0, 51), np.linspace(-1.0, 1.0, 101))
result = TwoPointCorrelationFunction('smu', edges,
                                     data_positions1=pos_data.T, data_weights1=np.ones(pos_data.shape[0]),
                                     randoms_positions1=pos_rand.T, randoms_weights1=np.ones(pos_rand.shape[0]),
                                     engine='corrfunc', nthreads=args.nthreads)
ells = (0, 2, 4)
s, xiell = result(ells=ells, return_sep=True)

np.savetxt(output_name, np.column_stack([s, xiell[0], xiell[1], xiell[2]]))
print("Saved {}".format(output_name))
