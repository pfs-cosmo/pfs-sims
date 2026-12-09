"""Measure the correlation function multipoles of the mock ELGs in one redshift bin with pycorr.

The Landy-Szalay estimator is evaluated in bins of (s, mu) and projected on multipoles. The samples, weights
and randoms are those of scripts/measure_pk.py (same options --ra-range, --assigned, --upweight, --iip, --p0),
so a correlation function and a power spectrum with the same options describe the same galaxies. The
random-random pairs are counted within each random catalogue and summed.

Outputs, in output/<cutout>/:
    xi_ell_<zmin>-<zmax><tag>.dat   s, xi0, xi2, xi4 (corrected for the radial integral constraint), xi0, xi2, xi4 (as measured)
    xi_ell_<zmin>-<zmax><tag>.npz   the above plus xi(s, mu), the normalized pair counts, the matrix of the constraint, ...

Radial integral constraint. The randoms take their redshifts from the data, which removes the density
fluctuations along the line of sight that are common to the whole footprint and lowers the measured
correlation function. As in measure_pk.py this is modelled for shells of width --dz-ric, here as a matrix
that gives the effect for any correlation function (scripts/xi_pairs.py):

    <xi_measured> = coupling @ xi_theory(s < smax) - ric_matrix @ xi_theory

with xi_theory = concatenate([xi_0(s_theory), xi_2(s_theory), xi_4(s_theory)]). The theory bins are the bins
of the measurement followed by wider ones up to --ric-smax, because the constraint also depends on the
correlation function beyond the measured range. "coupling" is the identity unless bins of mu have no pairs (see
the theta-cut). The corrected multipoles ("xi") assume that the correlation function is the corrected one
within the measured range and zero beyond it; what remains is in "window":

    <xi> = window @ xi_theory,      window = (1 - ric_matrix[measured bins])^-1 (coupling - ric_matrix).

The constraint is that of the catalogue as it was made: the redshift distribution of the randoms is tied to the
data of the whole catalogue, also if --ra-range selects one field of it, and each field is normalized by itself.

Fibre assignment. --assigned, --upweight and --iip select the galaxies with a fibre and weight galaxies and
randoms as measure_pk.py does. --theta-cut leaves out all pairs closer than the given angle in the galaxy-galaxy,
galaxy-random and random-random counts. Bins of (s, mu) that lose all their pairs (mu close to 1 at small s) are
left out of the multipoles, which are then normalized to the remaining range of mu, as pycorr does with
ignore_nan. The results with all pairs are kept in the .npz file as xi_all_pairs and xi_ls_all_pairs.
"""
import argparse
import os
import time

import numpy as np

import common
import measure_pk as mp
import xi_pairs

ELLS = (0, 2, 4)


def fold(counts):
    """Counts in bins of mu from -1 to 1 -> bins of |mu|."""
    n = counts.shape[1]//2
    return counts[:, n:] + counts[:, n-1::-1]


def pair_counts(data, rand, nrand, edges, nthreads=1):
    """Normalized, folded pair counts of all pairs: galaxy-galaxy, galaxy-random and random-random (the latter
    within each of nrand parts of the randoms), and the mean separation of the pairs in each bin of s."""
    from pycorr import TwoPointCounter
    kwargs = dict(engine='corrfunc', nthreads=nthreads, position_type='pos', los='midpoint')
    wd, wr = data['w']*data['w_fkp'], rand['w']*rand['w_fkp']
    t = time.time()
    dd = TwoPointCounter('smu', edges, positions1=data['pos'], weights1=wd, **kwargs)
    print("galaxy-galaxy pairs: %.0f s" % (time.time() - t), flush=True)
    parts = np.array_split(np.arange(len(wr)), nrand)
    dr, rr, dr_norm, rr_norm, sep = 0.0, 0.0, 0.0, 0.0, 0.0
    for i, part in enumerate(parts):
        t = time.time()
        c = TwoPointCounter('smu', edges, positions1=data['pos'], weights1=wd, positions2=rand['pos'][part], weights2=wr[part], **kwargs)
        dr, dr_norm = dr + c.wcounts, dr_norm + c.wnorm
        c = TwoPointCounter('smu', edges, positions1=rand['pos'][part], weights1=wr[part], **kwargs)
        rr, rr_norm = rr + c.wcounts, rr_norm + c.wnorm
        with np.errstate(invalid='ignore'):
            sep = sep + np.nan_to_num(c.seps[0])*c.wcounts
        print("randoms part %d/%d: %.0f s" % (i + 1, nrand, time.time() - t), flush=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        sep = sep.sum(axis=1)/rr.sum(axis=1)
    norms = {'dd': dd.wnorm, 'dr': dr_norm, 'rr': rr_norm}
    return {'dd': fold(dd.wcounts)/dd.wnorm, 'dr': fold(dr)/dr_norm, 'rr': fold(rr)/rr_norm}, norms, parts, sep


def close_counts(data, rand, parts, norms, theta_cut, s_edges, mu_edges, nthreads=1):
    """Normalized counts of the pairs closer than theta_cut [deg], as pair_counts."""
    wd, wr = data['w']*data['w_fkp'], rand['w']*rand['w_fkp']
    kwargs = dict(theta_max=theta_cut, s_edges=s_edges, mu_edges=mu_edges, nthreads=nthreads)
    t = time.time()
    dd, n_dd = xi_pairs.close_pair_counts(data['pos'], wd, **kwargs)
    dr, n_dr = xi_pairs.close_pair_counts(data['pos'], wd, rand['pos'], wr, **kwargs)
    rr, n_rr = 0.0, 0
    for part in parts:
        c, n = xi_pairs.close_pair_counts(rand['pos'][part], wr[part], **kwargs)
        rr, n_rr = rr + c, n_rr + n
    print("pairs closer than %g deg (any separation): %d galaxy-galaxy, %d galaxy-random, %d random-random (%.0f s)"
          % (theta_cut, n_dd//2, n_dr, n_rr//2, time.time() - t), flush=True)
    return {'dd': dd/norms['dd'], 'dr': dr/norms['dr'], 'rr': rr/norms['rr']}


def landy_szalay(counts, floor=None):
    """xi(s, mu) and the bins with pairs. floor: random-random counts of all pairs; bins that keep less than
    1e-9 of them are empty (rounding of the difference of two counts)."""
    valid = counts['rr'] > (0.0 if floor is None else 1e-9*floor)
    with np.errstate(invalid='ignore', divide='ignore'):
        xi = (counts['dd'] - 2.0*counts['dr'] + counts['rr'])/counts['rr']
    return np.where(valid, xi, np.nan), valid


def theory_bins(s_edges, smax_theory, ds_far):
    """Edges of the theory bins of the constraint: those of the measurement, then wider ones up to smax_theory."""
    n_far = max(int(np.ceil((smax_theory - s_edges[-1])/ds_far - 1e-9)), 0)
    return np.concatenate([s_edges, s_edges[-1] + ds_far*np.arange(1, n_far + 1)])


def constraint_matrices(response, valid, mu_edges, n_s):
    """Matrices of the multipoles for a response in bins of (s, mu): (ric_matrix, coupling, window), with the
    multipoles concatenated along both axes."""
    n_l, n_t = response.shape[2:]
    ric = xi_pairs.project_to_multipoles(response, valid, mu_edges, ELLS).reshape(n_l*n_s, n_l*n_t)
    K = xi_pairs.multipole_coupling(valid, mu_edges, ELLS)          # [s, l, l']
    coupling = np.zeros((n_l, n_s, n_l, n_t))
    for i in range(n_s):
        coupling[:, i, :, i] = K[i]
    coupling = coupling.reshape(n_l*n_s, n_l*n_t)
    measured = (np.arange(n_l)[:, None]*n_t + np.arange(n_s)[None, :]).ravel()     # theory bins that are bins of the measurement
    # separations without pairs: no measurement, no correction
    good = np.isfinite(ric).all(axis=1)
    ric, coupling = np.where(good[:, None], ric, 0.0), np.where(good[:, None], coupling, 0.0)
    deconvolve = np.linalg.inv(np.eye(n_l*n_s) - ric[:, measured])
    return ric, coupling, deconvolve @ (coupling - ric), deconvolve, good


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zbin", type=int, choices=range(len(common.ZBINS)),
                        help="index of the redshift bin: " + ", ".join("{}: {}-{}".format(i, lo, hi) for i, (lo, hi) in enumerate(common.ZBINS)))
    parser.add_argument("--cutout", default=common.DEFAULT_CUTOUT,
                        help="subdirectory of FS2_DIR with the catalogue and randoms (default: %(default)s)")
    parser.add_argument("--nrand", type=int, default=30, help="number of random catalogues to use (default: %(default)s)")
    parser.add_argument("--smax", type=float, default=200.0, help="largest separation [Mpc/h] (default: %(default)s)")
    parser.add_argument("--ds", type=float, default=4.0, help="width of the bins in separation [Mpc/h] (default: %(default)s)")
    parser.add_argument("--nmu", type=int, default=100, help="number of bins in mu from -1 to 1; an even number (default: %(default)s)")
    parser.add_argument("--p0", type=float, default=1.0e4, help="P_FKP of the FKP weights [(Mpc/h)^3] (default: %(default)s)")
    parser.add_argument("--no-ric", action="store_true", help="do not model the radial integral constraint")
    parser.add_argument("--dz-ric", type=float, default=0.01,
                        help="width of the redshift shells of the radial integral constraint (default: %(default)s)")
    parser.add_argument("--ric-smax", type=float, default=1000.0,
                        help="largest separation of the theory bins of the constraint [Mpc/h] (default: %(default)s)")
    parser.add_argument("--ric-ds", type=float, default=20.0, help="width of the theory bins beyond --smax [Mpc/h] (default: %(default)s)")
    parser.add_argument("--ric-nrand", type=int, default=3, help="random catalogues from which the constraint is computed (default: %(default)s)")
    parser.add_argument("--ric-points", type=int, default=40000,
                        help="randoms of the whole catalogue around which the sums of the constraint are done (default: %(default)s)")
    parser.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", os.cpu_count())),
                        help="default: $OMP_NUM_THREADS, or all cores if unset")
    parser.add_argument("--ra-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                        help="only use galaxies and randoms in this RA range [deg]; MIN > MAX for a range through RA = 0 (default: all)")
    parser.add_argument("--assigned", action="store_true",
                        help="measure the galaxies with a fibre (FA_ASSIGNED), with randoms weighted to follow them")
    parser.add_argument("--upweight", action="store_true",
                        help="measure the galaxies with a fibre weighted by FA_WEIGHT; the randoms are weighted by FA_COMP")
    parser.add_argument("--iip", action="store_true",
                        help="measure the galaxies with a fibre weighted by FA_IIP; the randoms are weighted by FA_REACH")
    parser.add_argument("--theta-cut", type=float, default=None, metavar="DEG",
                        help="leave out all pairs with an angular separation below this value [deg] (default: no cut)")
    parser.add_argument("--tag", default=None,
                        help="suffix of the output file names (default: built from --no-ric, --ra-range, --assigned, --upweight, --iip and --theta-cut, "
                             "as in measure_pk.py)")
    args = parser.parse_args(argv)
    if args.assigned + args.upweight + args.iip > 1:
        parser.error("--assigned, --upweight and --iip are three treatments of the galaxies with a fibre; give one of them")
    if args.nmu % 2:
        parser.error("--nmu must be even")
    if args.iip:
        args.upweight = 'iip'
    return args


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    zmin, zmax = common.ZBINS[args.zbin]
    tag = args.tag
    if tag is None:
        tag = ("_noRIC" if args.no_ric else "") + ("" if args.ra_range is None else "_ra%g-%g" % tuple(args.ra_range)) \
            + ("_assigned" if args.assigned else "") + ("_iip" if args.iip else "_upweighted" if args.upweight else "") \
            + ("" if args.theta_cut is None else "_thetacut%g" % args.theta_cut)
    s_edges = args.ds*np.arange(int(round(args.smax/args.ds)) + 1)
    mu_edges = np.linspace(0.0, 1.0, args.nmu//2 + 1)
    n_s = len(s_edges) - 1

    sample = dict(assigned=args.assigned, upweight=args.upweight)
    data, rand = mp.load_bin(args.cutout, zmin, zmax, args.nrand, args.p0, ra_range=args.ra_range, **sample)
    z_eff = mp.effective_redshift(rand)
    print("%s, %g <= z < %g: %d galaxies, %d randoms, z_eff = %.3f" % (args.cutout, zmin, zmax, len(data['z']), len(rand['z']), z_eff), flush=True)

    # pair counts and the Landy-Szalay estimate, with all pairs and without the close ones
    counts, norms, parts, sep = pair_counts(data, rand, args.nrand, (s_edges, np.linspace(-1.0, 1.0, args.nmu + 1)), nthreads=args.nthreads)
    results = {'_all_pairs' if args.theta_cut is not None else '': landy_szalay(counts)}
    close = None
    if args.theta_cut is not None:
        close = close_counts(data, rand, parts, norms, args.theta_cut, s_edges, mu_edges, nthreads=args.nthreads)
        results[''] = landy_szalay({key: counts[key] - close[key] for key in counts}, floor=counts['rr'])
        print("galaxy-galaxy pairs within %g Mpc/h removed by the cut: %.4f%%" % (s_edges[-1], 100.0*close['dd'].sum()/counts['dd'].sum()))

    out = {}
    for suffix, (xi_smu, valid) in results.items():
        out['xi_smu' + suffix], out['valid' + suffix] = xi_smu, valid
        out['xi_ls' + suffix] = xi_pairs.project_to_multipoles(xi_smu, valid, mu_edges, ELLS)

    # radial integral constraint
    if not args.no_ric:
        t = time.time()
        z_edges = np.linspace(zmin, zmax, int(round((zmax - zmin)/args.dz_ric)) + 1)
        t_edges = theory_bins(s_edges, args.ric_smax, args.ric_ds)
        if args.ra_range is None:
            whole, inside = rand, np.ones(len(rand['z']), dtype=bool)
        else:
            # the redshifts of the randoms follow the data of the whole catalogue (for --assigned the weights of
            # these randoms are calibrated on the whole catalogue, not on the field)
            _, whole = mp.load_bin(args.cutout, zmin, zmax, min(args.nrand, args.ric_nrand), args.p0, **sample)
            inside = common.in_ra_range(np.degrees(np.arctan2(whole['pos'][:, 1], whole['pos'][:, 0])) % 360.0, args.ra_range)
        ric = xi_pairs.ric_response(whole, inside, z_edges, s_edges, mu_edges, t_edges, ells=ELLS, theta_cut=args.theta_cut,
                                    n_y=args.ric_points, nthreads=args.nthreads)
        print("radial integral constraint: %d shells, measured region = %.3f of the catalogue; sums around %d randoms (%d in the region), "
              "%d randoms for the pairs, %d for the shells (%.0f s)"
              % (len(z_edges) - 1, ric['fraction'], ric['n_y'], ric['n_y_inside'], ric['n_x'], ric['n_c'], time.time() - t), flush=True)
        # bins without pairs in the subsample (and, for all pairs, the bins emptied by the cut) take the nearest bin in mu
        response = xi_pairs.fill_along_mu(ric['response'], ric['rr'] > 0)
        for suffix, (xi_smu, valid) in results.items():
            ric_matrix, coupling, window, deconvolve, good = constraint_matrices(response, valid, mu_edges, n_s)
            xi_ls = out['xi_ls' + suffix].ravel()
            xi = np.where(good, deconvolve @ np.where(good, xi_ls, 0.0), np.nan)
            out.update({'xi' + suffix: xi.reshape(len(ELLS), n_s), 'ric_matrix' + suffix: ric_matrix, 'coupling' + suffix: coupling,
                        'window' + suffix: window})
        shift = out['xi'] - out['xi_ls']
        print("correction of the monopole at s = %s Mpc/h: %s" % (np.round(0.5*(s_edges[1:] + s_edges[:-1])[[5, 12, 25, 37]], 0), np.round(shift[0][[5, 12, 25, 37]], 6)))
        out.update(ric_response=response, ric_enclosed=ric['enclosed'], ric_rr=ric['rr'], ric_fraction=ric['fraction'],
                   z_edges_ric=z_edges, s_edges_theory=t_edges, s_theory=0.5*(t_edges[1:] + t_edges[:-1]))
    else:
        for suffix in results:
            out['xi' + suffix] = out['xi_ls' + suffix]

    outdir = common.output_dir(args.cutout, create=True)
    name = outdir / "xi_ell_{}-{}{}".format(zmin, zmax, tag)
    s_centre = 0.5*(s_edges[1:] + s_edges[:-1])
    np.savez(str(name) + ".npz", s=np.where(np.isfinite(sep), sep, s_centre), s_centre=s_centre, s_edges=s_edges, mu_edges=mu_edges, ells=np.array(ELLS),
             z_eff=z_eff, zmin=zmin, zmax=zmax, p0=args.p0, n_data=len(data['z']), n_rand=len(rand['z']), nrand=args.nrand,
             theta_cut=np.nan if args.theta_cut is None else args.theta_cut, ric=not args.no_ric, dz_ric=args.dz_ric,
             **{'counts_' + key: value for key, value in counts.items()},
             **({} if close is None else {'counts_close_' + key: value for key, value in close.items()}), **out)
    np.savetxt(str(name) + ".dat", np.column_stack([np.where(np.isfinite(sep), sep, s_centre), *out['xi'], *out['xi_ls']]),
               header="s [Mpc/h], xi0, xi2, xi4 (%s), xi0, xi2, xi4 (Landy-Szalay as measured)"
                      % ("as measured: no radial integral constraint modelled" if args.no_ric else "corrected for the radial integral constraint"))
    print("Saved {}.dat and .npz ({:.0f} s in total)".format(name, time.time() - t_start))


if __name__ == "__main__":
    main()
