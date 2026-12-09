"""Pointings of the first data release (DR1) of the PFS cosmology survey, as a pointing list for a fiber-assignment run.

DR1 is taken to be every cosmology pointing with science exposures in the observing logs of pfs_co_fa
(pfs_co_fa/obslog/*/*.csv) up to --until. The script writes them, in the order and format of the full list of
the survey, to output/dr1/ppcList.ecsv and prints the areas. The fiber assignment then runs on that list:

    python scripts/make_fa_input.py --name dr1 --ppc-list output/dr1/ppcList.ecsv
    netflow-env/bin/python scripts/run_fa.py dr1
    python scripts/merge_fa.py dr1
    python scripts/make_catalogue.py --cutout dr1 --fa dr1
    python scripts/make_random.py --cutout dr1 --fa dr1

DR1 has two disjoint pieces, in the spring field (all of it in the placement spring_west of the FS2 octant) and
in the autumn field. They are independent volumes of the mock and are measured separately (PIECES).
"""
import argparse
import csv
import glob

import numpy as np
from astropy.table import Table

import common


OBSLOG_GLOB = str(common.REPO_DIR / "pfs_co_fa" / "obslog" / "*" / "*.csv")
FULL_PPC_LIST = common.REPO_DIR / "pfs_co_fa_mock" / "mock" / "data_raw" / "ppcList.ecsv"
DEFAULT_UNTIL = "2026-07-31"
# name of the fiber-assignment run, of the catalogue directory and of the output directory
NAME = "dr1"
DR1_DIR = common.OUTPUT_DIR / NAME
PPC_LIST = DR1_DIR / "ppcList.ecsv"
# pieces of DR1: RA range [deg] that selects them (measure_pk.py --ra-range)
PIECES = {"spring": (100.0, 177.0), "autumn": (300.0, 60.0)}


def piece_tag(piece):
    """Part of the file names of measure_pk.py that stands for a piece."""
    return "_ra%g-%g" % PIECES[piece]


def observed_codes(until=DEFAULT_UNTIL):
    """Codes of the cosmology pointings with science exposures issued up to the date `until` (YYYY-MM-DD, inclusive)."""
    codes = set()
    for path in sorted(glob.glob(OBSLOG_GLOB)):
        with open(path) as f:
            rows = list(csv.reader(f))
        header = [name.strip("# ") for name in rows[0]]
        if not {"sequence_name", "n_sps_exposures", "issued_at"} <= set(header):
            continue
        i_name, i_exp, i_date = (header.index(name) for name in ("sequence_name", "n_sps_exposures", "issued_at"))
        for row in rows[1:]:
            if len(row) <= max(i_name, i_exp, i_date) or not row[i_name].startswith("SSP_CO_"):
                continue
            try:
                exposures = float(row[i_exp])
            except ValueError:
                continue
            if exposures > 0 and row[i_date][:10] <= until:
                codes.add(row[i_name])
    return codes


def load_pointings(piece=None):
    """(RA, Dec) [deg] of the DR1 pointings (of one piece)."""
    ppc = Table.read(PPC_LIST, format="ascii.ecsv")
    ra, dec = np.array(ppc["ppc_ra"], dtype=np.float64) % 360.0, np.array(ppc["ppc_dec"], dtype=np.float64)
    keep = np.ones(len(ra), dtype=bool) if piece is None else common.in_ra_range(ra, PIECES[piece])
    return ra[keep], dec[keep]


def piece_areas(piece, footprint, n=2_000_000, seed=1):
    """Area [deg^2] of a piece inside the footprint and the placed FS2 octant: covered at least once, at least twice."""
    ra, dec = footprint.sample(n, rng=np.random.default_rng(seed))
    ncover = np.where(common.in_placed_octant(ra, dec), common.count_fov_coverage(ra, dec, *load_pointings(piece)), 0)
    area = footprint.mask.sum()*footprint.pixel_area/n
    return area*np.sum(ncover >= 1), area*np.sum(ncover >= 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--until", default=DEFAULT_UNTIL, help="last date (UTC) of the observations in DR1 (default: %(default)s)")
    args = parser.parse_args()

    ppc = Table.read(FULL_PPC_LIST, format="ascii.ecsv")
    code = np.array(ppc["ppc_code"]).astype(str)
    observed = observed_codes(args.until)
    unknown = sorted(observed - set(code))
    if unknown:
        print("observed pointings that are not in the survey list (ignored):", ", ".join(unknown))
    DR1_DIR.mkdir(parents=True, exist_ok=True)
    ppc = ppc[np.isin(code, sorted(observed))]
    ppc.meta["dr1_until"] = args.until
    ppc.write(PPC_LIST, format="ascii.ecsv", overwrite=True)

    footprint = common.Footprint()
    print("DR1 until {}: {} pointings -> {}".format(args.until, len(ppc), PPC_LIST))
    print("piece   pointings   area >=1 pass  >=2 passes [deg^2]")
    total = np.zeros(2)
    for piece in PIECES:
        areas = piece_areas(piece, footprint)
        total += areas
        print("{:7s} {:9d}   {:13.1f}  {:10.1f}".format(piece, len(load_pointings(piece)[0]), *areas))
    print("DR1: {:.1f} deg^2, {:.1f} deg^2 covered twice".format(*total))


if __name__ == "__main__":
    main()
