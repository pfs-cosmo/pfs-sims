"""Check of the radial integral constraint of scripts/calc_xi.py (scripts/xi_pairs.py) on mocks.

  python tests/validate_xi_ric.py mocks WORKDIR NMOCK [FIRST [SETS]]   # mocks FIRST .. FIRST+NMOCK-1: pair counts with both kinds of randoms
  python tests/validate_xi_ric.py model WORKDIR                 # matrices of the constraint for each field
  python tests/validate_xi_ric.py report WORKDIR
  python tests/validate_xi_ric.py identity                      # exact property of the matrix, no mocks needed

identity. A constant added to the density contrast is removed completely by the constraint, so the matrix applied
to xi = 1 (monopole, all separations) must give 1 in every bin of (s, mu). This holds if the theory bins contain
all pairs of the catalogue, so it is checked on a piece of the footprint that is smaller than the largest theory
bin, measured as a whole and in one half of it.

Each mock is a lognormal density field with a known power spectrum, sampled at the positions of random
catalogues of the survey mock (so it has the footprint and the redshift distribution of the survey) and moved
along the line of sight by the linear velocity field (redshift-space distortions, f = F_GROWTH). It is
measured in each of the three fields of the catalogue with two sets of randoms at the same positions on the sky:
    A: redshifts of the random catalogues, each moved by the shift of a mock galaxy drawn at random: the true
       selection function of the mock in redshift space,
    B: redshifts drawn from the mock galaxies of the whole footprint, as make_random.py does for the survey.
The difference of the two Landy-Szalay estimates is the effect of tying the redshifts. Both estimates are
normalized to the mean density of the field, so A has the usual integral constraint, which is part of the
matrix of B as well (xi_pairs.ric_response with shells=False gives it alone). The difference must equal

    <xi_B - xi_A> = -(ric_matrix_B - ric_matrix_A) @ xi_true,

with xi_true = the mean of the corrected xi_A within the measured range and the linear (Kaiser) multipoles of the
input power spectrum beyond it. The report also gives the prediction if the redshifts of the randoms were tied to
the data of the measured field alone, which is not how the catalogue is made, and the difference of the corrected
multipoles of B and A.

Why the randoms A are shifted. The redshift distribution of the survey mock, which the random catalogues carry,
has structure on scales of 1-2 Mpc/h along the line of sight that is common to the whole footprint (variance
0.05 in bins of 0.5 Mpc/h). The mock galaxies start from these redshifts and are moved by their velocities
(rms 2.8 Mpc/h), which smears the structure. Randoms with the unshifted redshifts then do not follow the mock,
and xi_A gets a spurious term at radial separations below about 12 Mpc/h (it changes the monopole by about
1.3e-4 * (28 Mpc/h / s), more than the effect to be tested at s < 40 Mpc/h).

With SETS = 1 (default) all mocks use the same random catalogues (RANDOMS). Their noise in the reference
measurement A is then the same in every mock and does not average out: the error from the scatter of the mocks is
too small, and the fields differ by more than it allows. With SETS > 1, mock i uses the set i % SETS of
len(RANDOMS) catalogues (SETS <= 10: the catalogues from 40 on are those of the mock galaxies).
"""
import os
import sys
import time

import numpy as np
from astropy.io import fits
from scipy import fft
from scipy.special import spherical_jn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import common            # noqa: E402
import measure_pk as mp  # noqa: E402
import calc_xi           # noqa: E402
import xi_pairs          # noqa: E402

NTHREADS = int(os.environ.get("OMP_NUM_THREADS", 16))
CUTOUT = "fs2_fdfc"
ZMIN, ZMAX = common.ZBINS[2]
Z_MARGIN = 0.05                      # galaxies are drawn in a wider range and selected after the shift along the line of sight
FIELDS = {'autumn': (300.0, 60.0), 'west': (100.0, 177.0), 'east': (177.0, 260.0)}
BIAS, F_GROWTH = 1.5, 0.9
NGRID = 1024
RHO_CLIP = 12.0                      # densities above this value (in units of the mean) are sampled as this value
POOL = range(40, 50)                 # random catalogues from which the mock galaxies are drawn
RANDOMS = range(0, 4)                # random catalogues used as randoms
P0 = 1.0e4
S_EDGES, MU_EDGES = 4.0*np.arange(51), np.linspace(0.0, 1.0, 51)
T_EDGES = calc_xi.theory_bins(S_EDGES, 1000.0, 20.0)
DZ_RIC = 0.01


def load_sky(index, zmin, zmax):
    with fits.open(common.random_path(CUTOUT, index)) as hdulist:
        d = hdulist[1].data
        sel = (d['Z'] >= zmin) & (d['Z'] < zmax)
        return np.array(d['RA'][sel], dtype=np.float64), np.array(d['DEC'][sel], dtype=np.float64), np.array(d['Z'][sel], dtype=np.float64)


def nz_table():
    """Number density as a function of redshift (that of the survey mock; only used for the FKP weights)."""
    with fits.open(common.random_path(CUTOUT, 0)) as hdulist:
        d = hdulist[1].data
        z, index = np.unique(d['Z'], return_index=True)
        return z.astype(np.float64), np.array(d['NZ'][index], dtype=np.float64)


def sample(ra, dec, z, table):
    unit = common.unit_vectors(ra, dec)
    return {'pos': unit*mp.comoving_distance(z)[:, None], 'z': z, 'w': np.ones(len(z)), 'w_fkp': 1.0/(1.0 + np.interp(z, *table)*P0), 'ra': ra}


def select(cat, ra_range):
    keep = common.in_ra_range(cat['ra'], ra_range)
    return {key: value[keep] for key, value in cat.items()}


def gaussian_field(seed, boxsize):
    """Gaussian field with the power spectrum BIAS^2 P_lin and the displacement field of the matter, on a mesh."""
    rng = np.random.default_rng(seed)
    k_fid, p_fid = mp.fiducial_pk(0.5*(ZMIN + ZMAX))
    cell = boxsize/NGRID
    white = fft.rfftn(rng.standard_normal((NGRID, NGRID, NGRID), dtype=np.float32), workers=NTHREADS)
    kx = 2.0*np.pi*np.fft.fftfreq(NGRID, d=cell).astype(np.float32)
    kz = 2.0*np.pi*np.fft.rfftfreq(NGRID, d=cell).astype(np.float32)
    k2 = kx[:, None, None]**2 + kx[None, :, None]**2 + kz[None, None, :]**2
    k2[0, 0, 0] = 1.0
    amplitude = np.sqrt(BIAS**2*np.interp(np.sqrt(k2), k_fid, p_fid)/cell**3).astype(np.float32)
    amplitude[0, 0, 0] = 0.0
    white *= amplitude
    del amplitude
    delta = fft.irfftn(white, s=(NGRID,)*3, workers=NTHREADS)
    white *= (1j/BIAS/k2).astype(np.complex64)
    psi = []
    for axis, k in enumerate((kx[:, None, None], kx[None, :, None], kz[None, None, :])):
        psi.append(fft.irfftn(white*k, s=(NGRID,)*3, workers=NTHREADS))
    return delta, psi


def make_mock(seed, table):
    """Mock galaxies of the whole footprint: sky position and observed redshift."""
    rng = np.random.default_rng([seed, 1])
    ra, dec, z = (np.concatenate(c) for c in zip(*[load_sky(i, ZMIN - Z_MARGIN, ZMAX + Z_MARGIN) for i in POOL]))
    unit = common.unit_vectors(ra, dec)
    chi = mp.comoving_distance(z)
    boxsize = 2.0*(chi.max() + 20.0)
    delta, psi = gaussian_field(seed, boxsize)
    cell = np.floor((unit*chi[:, None] + 0.5*boxsize)/(boxsize/NGRID)).astype(np.int64)
    cell = (cell[:, 0], cell[:, 1], cell[:, 2])
    rho = np.exp(delta[cell] - 0.5*delta.var(dtype=np.float64))
    keep = rng.random(len(z)) < np.minimum(rho, RHO_CLIP)/RHO_CLIP
    shift = F_GROWTH*sum(psi[axis][cell][keep]*unit[keep, axis] for axis in range(3))
    z_obs = np.interp(chi[keep] + shift, mp._CHI_TABLE, mp._Z_TABLE)
    inside = (z_obs >= ZMIN) & (z_obs < ZMAX)
    print("mock %d: %d galaxies, %.4f of the density above the clip, rms shift %.2f Mpc/h" % (seed, inside.sum(), np.mean(rho > RHO_CLIP), shift.std()), flush=True)
    return sample(ra[keep][inside], dec[keep][inside], z_obs[inside], table), shift


def shifted_randoms(sky, shift, rng):
    """Sky positions and redshifts of randoms with the selection function of the mock in redshift space: the
    redshifts of the random catalogues (loaded with the margin Z_MARGIN), moved like the galaxies."""
    ra, dec, z = sky
    z = np.interp(mp.comoving_distance(z) + rng.choice(shift, len(z)), mp._CHI_TABLE, mp._Z_TABLE)
    inside = (z >= ZMIN) & (z < ZMAX)
    return ra[inside], dec[inside], z[inside]


def run_mocks(work, nmock, first=0, sets=1):
    table = nz_table()
    assert len(RANDOMS)*sets <= min(POOL), "the sets of random catalogues must not reach those of the mock galaxies"
    edges = (S_EDGES, np.linspace(-1.0, 1.0, 2*(len(MU_EDGES) - 1) + 1))
    loaded = None
    for seed in range(first, first + nmock):
        out = os.path.join(work, "mock%03d.npz" % seed)
        if os.path.exists(out):
            continue
        t = time.time()
        if loaded != seed % sets:
            loaded = seed % sets
            sky = [np.concatenate(c) for c in zip(*[load_sky(i + len(RANDOMS)*loaded, ZMIN - Z_MARGIN, ZMAX + Z_MARGIN) for i in RANDOMS])]
        data, shift = make_mock(seed, table)
        rng = np.random.default_rng([seed, 2])
        ra_a, dec_a, z_a = shifted_randoms(sky, shift, rng)
        rand_a = sample(ra_a, dec_a, z_a, table)
        rand_b = sample(ra_a, dec_a, rng.choice(data['z'], len(z_a)), table)
        results = {}
        for field, ra_range in FIELDS.items():
            d = select(data, ra_range)
            for label, rand in (('a', rand_a), ('b', rand_b)):
                counts, _, _, _ = calc_xi.pair_counts(d, select(rand, ra_range), len(RANDOMS), edges, nthreads=NTHREADS)
                results['xi_%s_%s' % (label, field)], results['valid_%s_%s' % (label, field)] = calc_xi.landy_szalay(counts)
            results['n_' + field] = len(d['z'])
        np.savez(out, **results)
        print("mock %d done: %.0f s" % (seed, time.time() - t), flush=True)


def run_model(work):
    """Matrices of the constraint for each field: tied to the whole catalogue (as made) and to the field alone."""
    table = nz_table()
    rand = sample(*(np.concatenate(c) for c in zip(*[load_sky(i, ZMIN, ZMAX) for i in RANDOMS])), table)
    z_edges = np.linspace(ZMIN, ZMAX, int(round((ZMAX - ZMIN)/DZ_RIC)) + 1)
    path = os.path.join(work, "model.npz")
    out = dict(np.load(path)) if os.path.exists(path) else {}
    for field, ra_range in FIELDS.items():
        inside = common.in_ra_range(rand['ra'], ra_range)
        alone = (select(rand, ra_range), np.ones(inside.sum(), dtype=bool))
        for label, (cat, sel), shells in (('survey', (rand, inside), True), ('field', alone, True), ('norm', alone, False)):
            if 'response_%s_%s' % (label, field) in out:
                continue
            t = time.time()
            ric = xi_pairs.ric_response(cat, sel, z_edges, S_EDGES, MU_EDGES, T_EDGES, nthreads=NTHREADS, shells=shells)
            out['response_%s_%s' % (label, field)] = xi_pairs.fill_along_mu(ric['response'], ric['rr'] > 0)
            print("%s, constraint %s: %.0f s" % (field, label, time.time() - t), flush=True)
            np.savez(path, **out)


def identity():
    table = nz_table()
    ra, dec, z = (np.concatenate(c) for c in zip(*[load_sky(i, ZMIN, ZMAX) for i in RANDOMS]))
    keep = (ra > 0.0) & (ra < 6.0)
    rand = sample(ra[keep], dec[keep], z[keep], table)
    size = 2.0*np.linalg.norm(rand['pos'] - rand['pos'].mean(axis=0), axis=1).max()
    t_edges = calc_xi.theory_bins(S_EDGES, size, 20.0)
    z_edges = np.linspace(ZMIN, ZMAX, int(round((ZMAX - ZMIN)/DZ_RIC)) + 1)
    print("%d randoms, largest separation below %.0f Mpc/h" % (keep.sum(), size))
    for label, inside in (("measured region = catalogue", np.ones(keep.sum(), dtype=bool)), ("measured region = half of the catalogue", rand['ra'] < 3.0)):
        for shells in (True, False):
            ric = xi_pairs.ric_response(rand, inside, z_edges, S_EDGES, MU_EDGES, t_edges, theta_cut=0.05, n_y=20000, n_x=300000, n_c=300000, nthreads=NTHREADS, shells=shells)
            enclosed = ric['enclosed'][ric['rr'] > 0]
            print("%-42s %-28s response to xi = 1: mean %.5f, min %.5f, max %.5f over %d bins of (s, mu)"
                  % (label, "redshifts tied to the data" if shells else "normalization only", enclosed.mean(), enclosed.min(), enclosed.max(), len(enclosed)))


def kaiser_multipoles(s):
    """Linear multipoles of the input power spectrum with redshift-space distortions, [xi0, xi2, xi4](s)."""
    k_fid, p_fid = mp.fiducial_pk(0.5*(ZMIN + ZMAX))
    k = np.linspace(1e-4, 2.0, 200001)
    p = BIAS**2*np.interp(k, k_fid, p_fid)*np.exp(-(k/0.5)**2)
    beta = F_GROWTH/BIAS
    factors = (1.0 + 2.0*beta/3.0 + beta**2/5.0, 4.0*beta/3.0 + 4.0*beta**2/7.0, 8.0*beta**2/35.0)
    return np.array([(-1)**(ell//2)*factor*np.array([np.trapezoid(k**2*p*spherical_jn(ell, k*r), k) for r in s])/(2.0*np.pi**2)
                     for ell, factor in zip((0, 2, 4), factors)])


def report(work):
    files = sorted(f for f in os.listdir(work) if f.startswith("mock") and f.endswith(".npz"))
    mocks = [np.load(os.path.join(work, f)) for f in files]
    model = np.load(os.path.join(work, "model.npz"))
    ells, n_s, n_t = (0, 2, 4), len(S_EDGES) - 1, len(T_EDGES) - 1
    s = 0.5*(S_EDGES[1:] + S_EDGES[:-1])
    far = kaiser_multipoles(0.5*(T_EDGES[1:] + T_EDGES[:-1])[n_s:])
    valid = np.ones((n_s, len(MU_EDGES) - 1), dtype=bool)
    project = lambda xi: xi_pairs.project_to_multipoles(xi, valid, MU_EDGES, ells)
    groups = [(4, 10), (10, 20), (20, 35), (35, 50)]      # bins of s: 16-40, 40-80, 80-140, 140-200 Mpc/h
    print("%d mocks; mean over mocks, in ranges of s; errors: scatter between mocks / sqrt(N)" % len(mocks))
    total = {key: np.zeros((3, len(groups))) for key in ('diff', 'var', 'survey', 'field', 'norm', 'far', 'resid', 'resid_var', 'xi')}
    for field in FIELDS:
        xi_a = np.array([project(m['xi_a_' + field]) for m in mocks])
        xi_b = np.array([project(m['xi_b_' + field]) for m in mocks])
        diff = xi_b - xi_a
        matrices = {label: calc_xi.constraint_matrices(model['response_%s_%s' % (label, field)], valid, MU_EDGES, n_s) for label in ('survey', 'field', 'norm')}
        corrected_a = np.array([(matrices['norm'][3] @ x.ravel()).reshape(3, n_s) for x in xi_a])
        corrected_b = np.array([(matrices['survey'][3] @ x.ravel()).reshape(3, n_s) for x in xi_b])
        truth = np.concatenate([corrected_a.mean(axis=0), far], axis=1).ravel()
        truth_near = np.concatenate([corrected_a.mean(axis=0), 0.0*far], axis=1).ravel()
        pred = {label: -((matrices[label][0] - matrices['norm'][0]) @ truth).reshape(3, n_s) for label in ('survey', 'field')}
        pred['far'] = -((matrices['survey'][0] - matrices['norm'][0]) @ (truth - truth_near)).reshape(3, n_s)
        pred['norm'] = -(matrices['norm'][0] @ truth).reshape(3, n_s)
        resid = corrected_b - corrected_a
        print("\n%s (%d galaxies per mock)" % (field, np.mean([m['n_' + field] for m in mocks])))
        print("  l  s [Mpc/h]   xi_A         xi_B - xi_A [1e-4]   model [1e-4]  (of which s>200)   model, field alone   corrected B - A [1e-4]")
        for li, ell in enumerate(ells):
            for gi, (lo, hi) in enumerate(groups):
                mean = lambda x: x[..., li, lo:hi].mean(axis=-1)
                d, r = mean(diff), mean(resid)
                err, rerr = d.std(ddof=1)/np.sqrt(len(d)), r.std(ddof=1)/np.sqrt(len(r))
                print("  %d  %3.0f-%3.0f   %10.6f   %7.3f +- %5.3f   %9.3f   %9.3f   %14.3f   %12.3f +- %5.3f"
                      % (ell, S_EDGES[lo], S_EDGES[hi], mean(xi_a).mean(), 1e4*d.mean(), 1e4*err, 1e4*mean(pred['survey']), 1e4*mean(pred['far']),
                         1e4*mean(pred['field']), 1e4*r.mean(), 1e4*rerr))
                for key, value in (('diff', d.mean()), ('var', err**2), ('survey', mean(pred['survey'])), ('field', mean(pred['field'])), ('norm', mean(pred['norm'])),
                                   ('far', mean(pred['far'])), ('resid', r.mean()), ('resid_var', rerr**2), ('xi', mean(xi_a).mean())):
                    total[key][li, gi] += value/len(FIELDS)
    print("\nmean of the three fields")
    print("  l  s [Mpc/h]   xi_A         xi_B - xi_A [1e-4]   model [1e-4]   measured/model    model, field alone   corrected B - A [1e-4]   constraint of A alone [1e-4]")
    for li, ell in enumerate(ells):
        for gi, (lo, hi) in enumerate(groups):
            err = np.sqrt(total['var'][li, gi]/len(FIELDS))
            print("  %d  %3.0f-%3.0f   %10.6f   %7.3f +- %5.3f   %9.3f   %6.3f +- %5.3f   %14.3f   %12.3f +- %5.3f   %12.3f"
                  % (ell, S_EDGES[lo], S_EDGES[hi], total['xi'][li, gi], 1e4*total['diff'][li, gi], 1e4*err, 1e4*total['survey'][li, gi],
                     total['diff'][li, gi]/total['survey'][li, gi], abs(err/total['survey'][li, gi]), 1e4*total['field'][li, gi],
                     1e4*total['resid'][li, gi], 1e4*np.sqrt(total['resid_var'][li, gi]/len(FIELDS)), 1e4*total['norm'][li, gi]))


if __name__ == "__main__":
    mode, work = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    if work is not None:
        os.makedirs(work, exist_ok=True)
    if mode == "mocks":
        run_mocks(work, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(sys.argv[5]) if len(sys.argv) > 5 else 1)
    elif mode == "model":
        run_model(work)
    elif mode == "report":
        report(work)
    elif mode == "identity":
        identity()
    else:
        raise SystemExit(__doc__)
