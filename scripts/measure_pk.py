"""Measure the power spectrum multipoles of the mock ELGs in one redshift bin with PolyBin3D.

The window-deconvolved ("unwindowed") estimator of Philcox & Floss (2024) is used, with the radial
integral constraint included in the normalization (the randoms take their redshifts from the data).
Besides the bandpowers, the script computes the theory matrix that relates a finely binned model to
the measured bandpowers:

    <P_hat> = window @ concatenate([P_0(k_th), P_2(k_th), P_4(k_th)])

with k_th the centers of the theory bins. Outputs, in output/<cutout>/:
    pk_ell_<zmin>-<zmax>.dat   k, P0, P2, P4 (unwindowed, shot-noise subtracted), P0, P2, P4 (windowed FKP)
    pk_ell_<zmin>-<zmax>.npz   the above plus the Fisher matrix, theory matrix, window, shot noise, binning, ...
The Monte Carlo realizations of the Fisher/theory matrices are cached in output/<cutout>/pk_cache/,
so an interrupted run resumes and --n-fisher can be increased later.

Sparse redshift bins. Where the redshift distribution starts or ends inside the redshift range (0.6 < z < 0.9: no
ELGs below z = 0.69), the bins of the radial constraint at that end hold few or no randoms. The average over such
a bin divides by a sum of tails of the painted density that can be close to zero, which makes the Monte Carlo
realizations of the Fisher matrix noisy (in one case by tens of percent at k > 0.1 h/Mpc). The bins at both ends
are therefore merged until each end bin holds --ric-min-fraction of the randoms.

Radial integral constraint of one field. make_random.py draws the redshifts of the randoms from the galaxies of
the whole catalogue. With --ra-range the density in a redshift shell is therefore tied to the data of all fields,
of which the measured field holds the share f (of the weight of the randoms), and the field is normalized to its
own mean density. The other fields are independent volumes, and the variance of a shell mean scales inversely with
the area, so the covariance of the measured density field is the mixture

    f * (shells tied within the field) + (1 - f) * (global integral constraint of the field only),

which scripts/calc_xi.py confirms to 1% of the effect with the sums over the whole catalogue. The Fisher and theory
matrices are linear in that covariance, so they are the same mixture: besides the realizations with the radial
constraint, --n-ric-global realizations with the global constraint are computed with the same random fields, and
(1 - f) times their mean difference is added. Without --ra-range f = 1. --ric-fraction sets f by hand (1 for
randoms that take their redshifts from the galaxies of the field itself). The covariance of --n-cov is that of the
constraint within the field (f = 1).

Covariance. --n-cov N --pk-cov FILE adds the Gaussian covariance of the bandpowers for the mask, weights and
integral constraints of the sample: the covariance of the numerator for a clustering signal with the multipoles
given in FILE (columns k, P0, P2, P4; without shot noise) plus the shot noise of the sample, from N Monte Carlo
realizations. The .npz file then holds cov_num (numerator), cov (unwindowed bandpowers, F^-1 cov_num F^-T) and
cov_fkp (windowed FKP bandpowers), ordered like the bandpowers: all k-bins of l = 0, then l = 2, ... There are
no non-Gaussian terms (trispectrum, super-sample covariance) in it. With --theta-cut, cov_num is still that of
the numerator with all pairs (the pairs left out are a negligible part of its variance), normalized with the
Fisher matrix of the estimator without the close pairs.

Fibre assignment. --assigned measures the galaxies with a fibre (column FA_ASSIGNED of a catalogue made
with make_catalogue.py --fa). The randoms are then weighted to follow that sample: by the fraction of
galaxies with a fibre among those covered by the same number of pointings (FA_NCOVER), and by the ratio
of the redshift distributions of the assigned and of all galaxies. --theta-cut leaves all pairs closer
than the given angle out of the estimator and of its expectation (scripts/theta_cut.py); the theory bins
of the window then extend to --theta-cut-kmax, because the cut couples the bandpowers to the power at
high k. The results without the cut are kept in the .npz file as pk_all_pairs and window_all_pairs.
--ra-range selects one field of a survey catalogue, e.g. --ra-range 300 60 for the autumn field.

--upweight also measures the galaxies with a fibre, each weighted by FA_WEIGHT: a galaxy with a fibre
stands for its own expected completeness from the pointings (FA_COMP) plus a share of that of the targets
without a fibre around it. The weighted sample then follows all galaxies times FA_COMP, so the randoms are
weighted by FA_COMP alone. This undoes the lower chance to get a fibre where targets are dense, which
otherwise lowers the clustering amplitude of the sample; the weights move within about 0.02 deg, so they are
meant to be used together with --theta-cut. This mode uses only what a survey has: the redshifts of the
randoms (Z_FAW) and the number density (NZ_FAW) are those built from the weighted galaxies with a fibre, not
Z and NZ, which come from all ELGs.

--iip is the same with weights measured instead of constructed: FA_IIP is the inverse of the fraction of
netflow realisations (run_fa.py --seed, fa_probability.py) in which the galaxy got a fibre. These weights restore
every galaxy that can get a fibre, so the randoms are weighted by FA_REACH, the chance that a position can be
reached at all; redshifts of the randoms and number density are Z_IIP and NZ_IIP.

Angular integral constraint. Fibre assignment gives every pointing the same number of fibres, which evens
out the projected density of the sample. --aic-nside N ties the mean density of the randoms to the data in
every HEALPix pixel of that resolution (as seen from the observer), i.e. it removes the mean of the density
contrast along each line of sight, and includes this in the Fisher and theory matrices. Any modulation of
the density across the sky on scales above the pixel size then drops out, at the price of the modes with
no variation along the line of sight. The shot noise is in that case estimated from unclustered mock
samples drawn from random catalogues that are not used as randoms (those after the first --nrand).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from astropy.io import fits

import common
import theta_cut as tc
from mesh import paint


# ---------------------------------------------------------------- catalogues
_Z_TABLE = np.linspace(0.0, 4.0, 40001)
_CHI_TABLE = None


# redshift and number-density columns of (catalogue, randoms) for --upweight: built from the weighted galaxies with a fibre
# (--upweight: weights FA_WEIGHT from the neighbours, randoms follow FA_COMP; --iip: inverse-probability weights FA_IIP
# from repeated fibre assignment, randoms follow FA_REACH)
UPWEIGHT_COLUMNS = {True: ({'nz_column': 'NZ_FAW'}, {'z_column': 'Z_FAW', 'nz_column': 'NZ_FAW'}),
                    'iip': ({'nz_column': 'NZ_IIP', 'weight_column': 'FA_IIP', 'comp_column': 'FA_REACH'},
                            {'z_column': 'Z_IIP', 'nz_column': 'NZ_IIP', 'weight_column': 'FA_IIP', 'comp_column': 'FA_REACH'})}


def comoving_distance(z):
    """Comoving distance [Mpc/h] (interpolated)."""
    global _CHI_TABLE
    if _CHI_TABLE is None:
        _CHI_TABLE = common.cosmo.comoving_distance(_Z_TABLE).value * common.H
    return np.interp(z, _Z_TABLE, _CHI_TABLE)


def load_sample(path, zmin, zmax, ra_range=None, z_column='Z', nz_column='NZ', weight_column='FA_WEIGHT', comp_column='FA_COMP'):
    """Objects of a catalogue/random file with zmin <= Z < zmax: positions [Mpc/h], redshift, n(z) and weights.

    ra_range = (min, max) [deg] selects a range in RA (min > max: through RA = 0). The fibre-assignment
    columns FA_ASSIGNED, FA_NCOVER, FA_COMP, FA_WEIGHT and NZ_FA are returned as 'assigned', 'ncover', 'geo',
    'fa_weight' and 'nz_fa' if present. z_column and nz_column name the columns with the redshift and the
    number density (Z_FAW and NZ_FAW: those built from the weighted galaxies with a fibre); weight_column and
    comp_column name the columns returned as 'fa_weight' and 'geo' (FA_IIP and FA_REACH for --iip)."""
    with fits.open(path) as hdulist:
        data = hdulist[1].data
        for name in (z_column, nz_column):
            if name not in data.names:
                raise SystemExit("{} has no column {}; make the catalogue and the randoms again with --fa.".format(path, name))
        sel = (data[z_column] >= zmin) & (data[z_column] < zmax)
        if ra_range is not None:
            sel &= common.in_ra_range(data['RA'], ra_range)
        ra, dec = np.radians(data['RA'][sel].astype(np.float64)), np.radians(data['DEC'][sel].astype(np.float64))
        z = data[z_column][sel].astype(np.float64)
        nz = data[nz_column][sel].astype(np.float64)
        # optional completeness/systematics weight
        w = data['WEIGHT'][sel].astype(np.float64) if 'WEIGHT' in data.names else np.ones(len(z))
        extra = {key: np.array(data[name][sel]) for key, name in (('assigned', 'FA_ASSIGNED'), ('ncover', 'FA_NCOVER'), ('geo', comp_column),
                                                                        ('fa_weight', weight_column), ('nz_fa', 'NZ_FA'))
                 if name in data.names}
    unit = np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)]).T
    return {'pos': unit*comoving_distance(z)[:, None], 'z': z, 'nz': nz, 'w': w, **extra}


def coverage_completeness(path, ra_range=None, nbins=20, min_per_bin=5000):
    """Expected fraction of galaxies with a fibre, relative to the fraction of all galaxies, as a function of
    what the pointings fix at a position on the sky: the number of pointings that cover it (FA_NCOVER) and
    the chance to get a fibre given the positions in their focal planes (FA_COMP: gaps and dead positions).

    FA_COMP is a model built from all targets; here it is calibrated on the galaxies of the catalogue (all
    redshifts): for each coverage, the fraction with a fibre in quantile bins of FA_COMP, interpolated
    linearly. Returns a function completeness(ncover, geo); its attribute by_coverage holds the mean per
    coverage. Catalogues without FA_COMP get one value per coverage."""
    with fits.open(path) as hdulist:
        data = hdulist[1].data
        sel = np.ones(len(data), dtype=bool) if ra_range is None else common.in_ra_range(data['RA'], ra_range)
        ncover, assigned = np.array(data['FA_NCOVER'][sel]), np.array(data['FA_ASSIGNED'][sel], dtype=np.float64)
        geo = np.array(data['FA_COMP'][sel], dtype=np.float64) if 'FA_COMP' in data.names else np.ones(len(ncover))
    mean = assigned.mean()
    tables, by_coverage = {}, {}
    for n in np.unique(ncover):
        s = ncover == n
        nb = int(np.clip(s.sum()//min_per_bin, 1, nbins)) if np.ptp(geo[s]) > 0 else 1
        q = np.quantile(geo[s], np.linspace(0.0, 1.0, nb + 1))
        b = np.clip(np.searchsorted(q, geo[s], side='right') - 1, 0, nb - 1)
        count = np.bincount(b, minlength=nb)
        x = np.bincount(b, weights=geo[s], minlength=nb)[count > 0]/count[count > 0]
        y = np.bincount(b, weights=assigned[s], minlength=nb)[count > 0]/count[count > 0]/mean
        tables[int(n)], by_coverage[int(n)] = (x, y), assigned[s].mean()/mean
    levels = np.array(sorted(tables))

    def completeness(ncover, geo=None):
        ncover = np.asarray(ncover)
        geo = np.ones(ncover.shape) if geo is None else np.asarray(geo, dtype=np.float64)
        out = np.zeros(ncover.shape)
        for n in np.unique(ncover):
            # a coverage without galaxies in the catalogue: as the next lower one (zero below the lowest)
            lower = levels[levels <= n]
            if len(lower) and n > 0:
                x, y = tables[int(lower[-1])]
                s = ncover == n
                out[s] = np.interp(geo[s], x, y)
        return out

    completeness.by_coverage = by_coverage
    return completeness


def load_bin(cutout, zmin, zmax, nrand, P0, ra_range=None, assigned=False, upweight=False):
    """Data and (concatenated) randoms of a redshift bin, with FKP weights.

    With assigned, the data are the galaxies with a fibre and the randoms are weighted to follow them. With
    upweight, the galaxies with a fibre carry their weights FA_WEIGHT and follow randoms weighted by FA_COMP;
    redshifts of the randoms and number densities are then those built from the weighted galaxies with a fibre."""
    columns = UPWEIGHT_COLUMNS[upweight] if upweight else ({}, {})
    data = load_sample(common.catalogue_path(cutout), zmin, zmax, ra_range, **columns[0])
    rands = [load_sample(common.random_path(cutout, i), zmin, zmax, ra_range, **columns[1]) for i in range(nrand)]
    rand = {key: np.concatenate([r[key] for r in rands]) for key in rands[0]}
    if upweight:
        if 'fa_weight' not in data or 'geo' not in rand:
            raise SystemExit("The weighted sample needs the column {weight_column} in the catalogue and {comp_column} in the randoms; "
                             "make them with --fa.".format(**{'weight_column': 'FA_WEIGHT', 'comp_column': 'FA_COMP', **columns[0]}))
        n_all, expected = len(data['z']), data['geo'].sum()
        data = {key: value[data['assigned']] for key, value in data.items()}
        data['w'] = data['w']*data['fa_weight']
        rand['w'] = rand['w']*rand['geo']
        # density of the weighted sample: that of all galaxies (as estimated from the weighted sample) times the expected completeness
        for cat in (data, rand):
            cat['nz'] = cat['nz']*cat['geo']
        # (the comparison with all galaxies is a check that only a mock allows; nothing else here uses the galaxies without a fibre)
        print("weights of the %d galaxies with a fibre (of %d): sum / sum of %s of all galaxies = %.4f, <w^2>/<w>^2 = %.3f, range %.2f-%.2f"
              % (len(data['z']), n_all, columns[0].get('comp_column', 'FA_COMP'), data['w'].sum()/expected, np.mean(data['w']**2)/np.mean(data['w'])**2,
                 data['w'].min(), data['w'].max()))
        inside = rand['w'] > 0
        rand = {key: value[inside] for key, value in rand.items()}
    elif assigned:
        for name, cat in (("catalogue", data), ("randoms", rand)):
            if 'ncover' not in cat or 'nz_fa' not in cat:
                raise SystemExit("--assigned needs the columns FA_NCOVER and NZ_FA in the {}; make them with --fa.".format(name))
        completeness = coverage_completeness(common.catalogue_path(cutout), ra_range)
        data = {key: value[data['assigned']] for key, value in data.items()}
        # expected density of the assigned sample relative to that of all galaxies, at the position of each object
        for cat in (data, rand):
            cat['comp'] = completeness(cat['ncover'], cat.get('geo'))
        print("fraction with a fibre by coverage, relative to the mean:", {n: round(float(f), 3) for n, f in completeness.by_coverage.items() if f > 0},
              "; with the focal-plane completeness the weights of the randoms span %.3f-%.3f (1st-99th percentile), rms %.3f"
              % (*np.percentile(rand['comp'][rand['comp'] > 0], [1, 99]), rand['comp'][rand['comp'] > 0].std()) if 'geo' in rand
              else "; no column FA_COMP: the focal-plane completeness is not in the weights")
        rand['w'] = rand['w']*rand['comp']*rand['nz_fa']/rand['nz']
        for cat in (data, rand):
            cat['nz'] = cat['nz_fa']*cat['comp']
        inside = rand['w'] > 0
        rand = {key: value[inside] for key, value in rand.items()}
    for cat in (data, rand):
        cat['w_fkp'] = 1.0/(1.0 + cat['nz']*P0)
    return data, rand


def mock_sample(cutout, index, zmin, zmax, P0, n_target, rng, ra_range=None, assigned=False, upweight=False):
    """Unclustered mock of the galaxy sample of load_bin, drawn from random catalogue number index."""
    mock = load_sample(common.random_path(cutout, index), zmin, zmax, ra_range, **(UPWEIGHT_COLUMNS[upweight][1] if upweight else {}))
    if upweight:
        keep = rng.random(len(mock['z'])) < mock['geo']*n_target/mock['geo'].sum()
        mock = {key: value[keep] for key, value in mock.items()}
        mock['nz'] = mock['nz']*mock['geo']
    elif assigned:
        comp = coverage_completeness(common.catalogue_path(cutout), ra_range)(mock['ncover'], mock.get('geo'))
        prob = comp*mock['nz_fa']/mock['nz']
        keep = rng.random(len(prob)) < prob*n_target/prob.sum()
        mock = {key: value[keep] for key, value in mock.items()}
        mock['nz'] = mock['nz_fa']*comp[keep]
    mock['w'] = np.ones(len(mock['z']))
    mock['w_fkp'] = 1.0/(1.0 + mock['nz']*P0)
    return mock


# ---------------------------------------------------------------- mesh
def box_geometry(data, rand, pad, kmax_grid):
    """Box enclosing the sample with padding, and a grid whose Nyquist frequency exceeds kmax_grid."""
    lo = np.minimum(data['pos'].min(axis=0), rand['pos'].min(axis=0))
    hi = np.maximum(data['pos'].max(axis=0), rand['pos'].max(axis=0))
    boxsize = (hi - lo) + pad
    boxcenter = 0.5*(hi + lo)
    gridsize = np.asarray(np.ceil(1.01*kmax_grid/(np.pi/boxsize)), dtype=int)
    gridsize += gridsize % 2
    return boxsize, boxcenter, gridsize


def paint_fields(data, rand, boxsize, gridsize, boxcenter, nthreads=1):
    """Density field, masks and normalizations needed by the estimators.

    The randoms are painted in four independent parts. The Fisher and theory matrices are quadratic in
    the pointing matrix, which contains the mask twice: as the factor n(x) and as the weights of the
    averages of the integral constraints. Each of these four places gets its own part of the randoms
    (mask_A, mask_IC_A, mask_B, mask_IC_B), which keeps their Poisson noise out of the matrices. With
    the same randoms for the factor and the weights of one pointing matrix, a constraint in bins with N
    randoms each would lower the matrices by 2/N per pointing matrix; that matters for the narrow
    lines of sight of the angular constraint."""
    wd, wr = data['w']*data['w_fkp'], rand['w']*rand['w_fkp']
    alpha = wd.sum()/wr.sum()
    alpha2 = (wd**2).sum()/(wr**2).sum()
    alpha_ic = data['w'].sum()/rand['w'].sum()
    dat_grid, dat_ic = paint(data['pos'], [wd, data['w']], boxsize, gridsize, boxcenter, nthreads=nthreads)
    parts = []
    for part in (slice(i, None, 4) for i in range(4)):
        ran_grid, ran_shot, ran_ic = paint(rand['pos'][part], [wr[part], wr[part]**2, rand['w'][part]], boxsize, gridsize, boxcenter, nthreads=nthreads)
        parts.append({'ran': ran_grid, 'shot': ran_shot, 'ic': ran_ic,
                      'mask': wd.sum()/wr[part].sum()*ran_grid, 'mask_IC': data['w'].sum()/rand['w'][part].sum()*ran_ic})
    ran, ran_shot, ran_ic = (sum(part[key] for part in parts) for key in ('ran', 'shot', 'ic'))
    volume = np.prod(boxsize)
    # normalization and shot noise of the standard (windowed) FKP estimator
    norm = np.sum(data['w']*data['w_fkp']**2*data['nz'])/volume
    P_shot = ((wd**2).sum() + alpha**2*(wr**2).sum())/volume/norm
    return {'density': dat_grid - alpha*ran,                 # data - alpha * randoms
            'density_IC': dat_ic - alpha_ic*ran_ic,          # the same without FKP weights
            'sum_wd': wd.sum(), 'sum_wd2': (wd**2).sum(), 'sum_w': data['w'].sum(),
            'mask': alpha*ran,                               # background density n(x), FKP weighted
            'mask_IC': alpha_ic*ran_ic,                      # background density without FKP weights
            'mask_shot': (alpha2 + alpha**2)*ran_shot,       # doubly weighted background density
            'mask_A': parts[0]['mask'], 'mask_IC_A': parts[1]['mask_IC'], 'mask_B': parts[2]['mask'], 'mask_IC_B': parts[3]['mask_IC'],
            'alpha': alpha, 'norm': norm, 'P_shot': P_shot}


def radial_edges(zmin, zmax, dz, open_ends=True):
    """Edges of the radial bins [Mpc/h] in which the mean density of the randoms is tied to the data.

    With open_ends, the first and last bins extend to zero and infinity. The painted fields have small tails outside
    the redshift range (from the mass-assignment kernel and its deconvolution); this keeps them in the normalization."""
    z_edges = np.linspace(zmin, zmax, int(round((zmax - zmin)/dz)) + 1)
    r_edges = comoving_distance(z_edges)
    if open_ends:
        r_edges[0], r_edges[-1] = 0.0, np.inf
    return r_edges


def merge_sparse_shells(r_edges, rand, min_fraction):
    """Radial bins with the bins at both ends merged until each end bin holds min_fraction of the randoms (by their
    weights without FKP weights), and the numbers of bins merged away at the two ends.

    A bin with few or no randoms (where the redshift distribution starts or ends inside the redshift range) has a
    painted background density that is mostly the tails of its neighbours and of the deconvolved mass-assignment
    kernel; their sum can be close to zero, and the average over the bin then amplifies the noise of the Monte
    Carlo realizations of the Fisher and theory matrices."""
    index = np.clip(np.searchsorted(r_edges, np.linalg.norm(rand['pos'], axis=1), side='right') - 1, 0, len(r_edges) - 2)
    share = np.bincount(index, weights=rand['w'], minlength=len(r_edges) - 1)/rand['w'].sum()
    lo, hi = 0, len(share) - 1
    while share[:lo+1].sum() < min_fraction and lo < hi - 1:
        lo += 1
    while share[hi:].sum() < min_fraction and hi > lo + 1:
        hi -= 1
    return np.concatenate([r_edges[:1], r_edges[lo+1:hi+1], r_edges[-1:]]), (lo, len(share) - 1 - hi)


def effective_redshift(rand):
    """z_eff = int dV n^2 w^2 z / int dV n^2 w^2, estimated from the randoms."""
    wgt = rand['w']*rand['w_fkp']**2*rand['nz']
    return np.sum(wgt*rand['z'])/np.sum(wgt)


def fiducial_pk(z):
    """Linear matter power spectrum [k in h/Mpc, P in (Mpc/h)^3], used to draw the Monte Carlo random fields."""
    from colossus.cosmology import cosmology
    cosmo = cosmology.setCosmology('FS2', params=dict(flat=True, H0=100.0*common.H, Om0=common.OMEGA_M, Ob0=common.OMEGA_B,
                                                       sigma8=common.SIGMA8, ns=common.NS, persistence=''))
    k = np.logspace(-4, 1, 400)
    return k, cosmo.matterPowerSpectrum(k, z=z)


# ---------------------------------------------------------------- estimator
def theory_edges(base, k_edges, dk_theory, margin):
    """Fine k-bins for the theory matrix, from the fundamental frequency to margin above the largest data bin."""
    kmin = np.ceil(np.max(base.kF)/dk_theory)*dk_theory
    return kmin + dk_theory*np.arange(int(np.floor((k_edges[-1] + margin - kmin)/dk_theory + 1e-6)) + 1)


def angular_bins(base, mask_IC, nside, min_weight=0.2):
    """Index of the angular bin of each mesh cell: the HEALPix pixel of its direction from the observer,
    renumbered consecutively. Pixels whose line of sight holds less than min_weight times the median
    amount of mask_IC (the edge of the survey, the empty part of the box) get -1: not constrained."""
    import healpy as hp
    x, y, z = base.r_arrs
    pix = np.empty(tuple(len(a) for a in (x, y, z)), dtype=np.int64)
    for i in range(len(x)):
        pix[i] = hp.vec2pix(nside, np.full((len(y), len(z)), x[i]), np.broadcast_to(y[:, None], (len(y), len(z))), np.broadcast_to(z[None, :], (len(y), len(z))))
    _, index = np.unique(pix, return_inverse=True)
    index = index.reshape(pix.shape)
    weight = np.bincount(index.ravel(), weights=mask_IC.ravel())
    valid = weight > min_weight*np.median(weight[weight > 0.01*weight.max()])
    renumber = np.where(valid, np.cumsum(valid) - 1, -1)
    return renumber[index].astype(np.int32)


def constrain_angular(pspec, density, density_IC, fields):
    """Impose the angular integral constraint on a density field: subtract from each cell the mask times
    the mean density contrast of its angular bin, Sum_bin density_IC / Sum_bin mask_IC."""
    bins, nbins = pspec.angular_bins_AIC, pspec.n_angular_bins_AIC
    inside = bins >= 0
    total = np.bincount(bins[inside], weights=density_IC[inside], minlength=nbins)
    weight = np.bincount(bins[inside], weights=fields['mask_IC'][inside], minlength=nbins)
    mean = np.divide(total, weight, out=np.zeros(nbins), where=weight != 0)
    out = np.array(density, dtype=np.float64)
    out[inside] -= fields['mask'][inside]*mean[bins[inside]]
    return out


def setup_estimator(fields, boxsize, gridsize, boxcenter, k_edges, lmax, z_eff, r_edges=None, backend='fftw', nthreads=1, aic_nside=None):
    """PolyBin3D base and power spectrum classes. The radial integral constraint is included if r_edges is given,
    the angular one (in HEALPix pixels of resolution aic_nside) if aic_nside is given."""
    # use the copy in PolyBin3D-PFS/ (the repository root also holds other checkouts whose directory name shadows the package)
    pfs_copy = str(common.REPO_DIR / "PolyBin3D-PFS")
    if os.path.isdir(pfs_copy) and pfs_copy not in sys.path:
        sys.path.insert(0, pfs_copy)
    import PolyBin3D as pb
    base = pb.PolyBin3D(boxsize, gridsize, Pk=fiducial_pk(z_eff), boxcenter=boxcenter,
                        pixel_window='none',  # already deconvolved by the painter
                        backend=backend, nthreads=nthreads, sightline='local')
    ric, aic = r_edges is not None, aic_nside is not None
    pspec = pb.PSpec(base, k_edges, lmax=lmax, mask=fields['mask'], mask_shot=fields['mask_shot'], applySinv=None, odd_l=False,
                     add_GIC=False, add_RIC=ric, mask_IC=fields['mask_IC'] if (ric or aic) else None, radial_bins_RIC=r_edges if ric else [],
                     add_AIC=aic, angular_bins_AIC=angular_bins(base, fields['mask_IC'], aic_nside) if aic else None)
    return base, pspec


def mock_numerators(pspec, fields, mocks, boxsize, gridsize, boxcenter, nthreads=1):
    """Numerators of unclustered mock samples, treated like the data: their mean is the shot-noise numerator.

    This includes what the angular integral constraint does to the noise, which the exact expression of
    shot_numerator does not. Each numerator is rescaled to the sum of squared weights of the data."""
    out = []
    for mock in mocks:
        wm = mock['w']*mock['w_fkp']
        grid, grid_ic = paint(mock['pos'], [wm, mock['w']], boxsize, gridsize, boxcenter, nthreads=nthreads)
        density = grid - wm.sum()/fields['sum_wd']*fields['mask']
        if pspec.add_AIC:
            density = constrain_angular(pspec, density, grid_ic - mock['w'].sum()/fields['sum_w']*fields['mask_IC'], fields)
        out.append(pspec.Pk_numerator(density)*fields['sum_wd2']/(wm**2).sum())
    return np.array(out)


def shot_numerator(pspec, mask_shot):
    """Poisson shot-noise numerator, p_bias = 1/2 Tr[dxi/dp N], with N(x,y) = delta_D(x-y) mask_shot(x).

    For the trivial weighting used here (S^-1 = 1) this is known exactly,
        p_bias[l,b] = 1/(2V) Sum_m [Sum_{k in b} Y_lm(k)] [Int dx mask_shot(x) Y_lm(x)],
    so no Monte Carlo average (pspec.compute_shot_contribution) is needed. The monopole is the number of
    modes in the bin times the integral of mask_shot; higher multipoles vanish up to discreteness effects."""
    base, Nk = pspec.base, pspec.Nk
    cell_volume = base.volume/base.gridsize.prod()
    ib = np.digitize(base.modk_grid, pspec.k_bins) - 1
    in_bin = (ib >= 0) & (ib < Nk)
    ib, deg = ib[in_bin], base.degeneracy_factor[in_bin]  # real FFTs store half of the modes
    out = np.zeros(pspec.N_bins)
    out[:Nk] = 0.5/base.volume*np.bincount(ib, weights=deg, minlength=Nk)*np.sum(mask_shot)*cell_volume
    for li in range(1, pspec.Nl):
        Ylm_fourier, Ylm_real = pspec.Ylm_fourier[2*li], pspec.Ylm_real[2*li]
        for m in range(len(Ylm_real)):
            mode_sum = np.bincount(ib, weights=deg*Ylm_fourier[m][in_bin], minlength=Nk)
            out[li*Nk:(li+1)*Nk] += 0.5/base.volume*mode_sum*np.sum(mask_shot*Ylm_real[m])*cell_volume
    return out


def file_signature(path, assigned=False, upweight=False):
    """Identifies the content of a catalogue/random file that a measurement uses: the number of rows and a hash
    of the columns read by load_sample (the fibre-assignment columns only for the samples that use them). Rewriting
    a file with the same content, or adding columns that the measurement does not use, keeps the signature."""
    names = ['RA', 'DEC', 'Z', 'NZ', 'WEIGHT'] + (['FA_ASSIGNED', 'FA_COMP', 'FA_WEIGHT'] if upweight else
                                                  ['FA_ASSIGNED', 'FA_NCOVER', 'FA_COMP', 'NZ_FA'] if assigned else [])
    h = hashlib.sha1()
    with fits.open(path) as hdulist:
        data = hdulist[1].data
        if upweight:
            # the redshift is Z_FAW where the file has it (randoms), Z otherwise (catalogue); the density is NZ_FAW
            names = ['RA', 'DEC', 'Z_FAW' if 'Z_FAW' in data.names else 'Z', 'NZ_FAW', 'WEIGHT', 'FA_ASSIGNED', 'FA_COMP', 'FA_WEIGHT']
        if upweight == 'iip':
            names = ['RA', 'DEC', 'Z_IIP' if 'Z_IIP' in data.names else 'Z', 'NZ_IIP', 'WEIGHT', 'FA_ASSIGNED', 'FA_REACH', 'FA_IIP']
        for name in names:
            if name in data.names:
                h.update(name.encode())
                h.update(np.ascontiguousarray(data[name]).tobytes())
        return [os.path.basename(path), len(data), h.hexdigest()]


def cache_key(args, zmin, zmax, k_edges, k_theory, files):
    """What the Monte Carlo realizations of the Fisher and theory matrices depend on; files: file_signature of each input."""
    return dict(zbin=[zmin, zmax], k_edges=np.round(k_edges, 10).tolist(), k_theory=np.round(k_theory, 10).tolist(), lmax=args.lmax,
                wide_angle=args.wide_angle, ric=not args.no_ric, dz_ric=args.dz_ric, ric_open_ends=True, split_randoms=4, p0=args.p0, pad=args.pad,
                nrand=args.nrand, ra_range=args.ra_range, assigned=args.assigned, aic_nside=args.aic_nside, files=files,
                **({'upweight': args.upweight} if args.upweight else {}),
                **({'ric_merged': list(args.ric_merged), 'ric_min_fraction': args.ric_min_fraction} if any(getattr(args, 'ric_merged', (0, 0))) else {}))


def cache_digest(key):
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def cached(path, func):
    """Load a Monte Carlo realization from the cache, or compute and store it."""
    if os.path.exists(path):
        with np.load(path) as f:
            return [f[key] for key in f.files]
    out = func()
    out = list(out) if isinstance(out, tuple) else [out]
    np.savez(path + '.tmp.npz', *out)
    os.replace(path + '.tmp.npz', path)
    return out


def global_constraint(pspec):
    """Context in which the pointing matrix of pspec has the global integral constraint in place of the radial one
    (with an angular constraint: that alone, which contains the global one)."""
    import contextlib

    @contextlib.contextmanager
    def switch():
        saved = pspec.add_RIC, pspec.add_GIC
        pspec.add_RIC, pspec.add_GIC = False, not getattr(pspec, 'add_AIC', False)
        try:
            yield
        finally:
            pspec.add_RIC, pspec.add_GIC = saved
    return switch()


def monte_carlo_global(pspec, fields, cache_dir, n_global, k_theory, lmax_theory, wide_angle=False):
    """Fisher and theory matrices with the global integral constraint in place of the radial one, for the first
    n_global random fields of monte_carlo (same seeds and parts of the randoms, so that the differences to those
    realizations carry little Monte Carlo noise)."""
    fishers, theories = [], []
    with global_constraint(pspec):
        for i in range(n_global):
            t = time.time()
            a, b = ('A', 'B') if i % 2 == 0 else ('B', 'A')
            masks = dict(maskA=fields['mask_'+a], maskB=fields['mask_'+b], maskA_IC=fields['mask_IC_'+a], maskB_IC=fields['mask_IC_'+b])
            fish, theory = cached(os.path.join(cache_dir, 'fisher_global%d.npz' % i),
                                  lambda: pspec.compute_theory_contribution(int(1e5) + i, k_theory, lmax_theory=lmax_theory, include_wideangle=wide_angle, **masks))
            fishers.append(fish)
            theories.append(theory)
            print("Fisher and theory matrix with the global constraint %d/%d: %.0f s" % (i+1, n_global, time.time()-t), flush=True)
    return np.array(fishers), np.array(theories)


def field_fraction(cutout, zmin, zmax, ra_range, nrand, P0, assigned=False, upweight=False):
    """Share of the field ra_range in the weight of the randoms of the whole catalogue (without FKP weights)."""
    _, whole = load_bin(cutout, zmin, zmax, nrand, P0, assigned=assigned, upweight=upweight)
    inside = common.in_ra_range(np.degrees(np.arctan2(whole['pos'][:, 1], whole['pos'][:, 0])) % 360.0, ra_range)
    return whole['w'][inside].sum()/whole['w'].sum()


def monte_carlo(pspec, fields, cache_dir, n_fisher, n_shot, k_theory, lmax_theory, wide_angle=False):
    """Fisher matrices and theory matrices (and, if n_shot > 0, shot-noise numerators) from independent random fields.

    The two pointing matrices use different parts of the randoms (see paint_fields); their order alternates
    between realizations, which makes the average symmetric in the two."""
    os.makedirs(cache_dir, exist_ok=True)
    fishers, theories, shots = [], [], []
    for i in range(n_shot):
        t = time.time()
        shots.append(cached(os.path.join(cache_dir, 'shot%d.npz' % i), lambda: pspec.compute_shot_contribution(int(1e6) + i))[0])
        print("shot noise %d/%d: %.0f s" % (i+1, n_shot, time.time()-t), flush=True)
    for i in range(n_fisher):
        t = time.time()
        a, b = ('A', 'B') if i % 2 == 0 else ('B', 'A')
        masks = dict(maskA=fields['mask_'+a], maskB=fields['mask_'+b])
        if pspec.add_RIC or getattr(pspec, 'add_AIC', False):
            masks.update(maskA_IC=fields['mask_IC_'+a], maskB_IC=fields['mask_IC_'+b])
        fish, theory = cached(os.path.join(cache_dir, 'fisher%d.npz' % i),
                              lambda: pspec.compute_theory_contribution(int(1e5) + i, k_theory, lmax_theory=lmax_theory, include_wideangle=wide_angle, **masks))
        fishers.append(fish)
        theories.append(theory)
        print("Fisher and theory matrix %d/%d: %.0f s" % (i+1, n_fisher, time.time()-t), flush=True)
    return np.array(fishers), np.array(theories), np.array(shots)


def load_pk_cov(path, lmax):
    """Multipoles of the clustering signal for the covariance: [k, P0, P2, ...] up to lmax, from a file with columns k, P0, P2, P4."""
    columns = np.loadtxt(path, unpack=True)
    return [np.ascontiguousarray(c) for c in columns[:2 + lmax//2]]


def monte_carlo_covariance(pspec, cache_dir, n_cov, pk_cov):
    """Gaussian covariance of the numerator (signal pk_cov = [k, P0, P2, ...] plus the shot noise of mask_shot),
    one estimate per independent random field. The cache files carry a hash of pk_cov."""
    os.makedirs(cache_dir, exist_ok=True)
    digest = hashlib.sha1(np.ascontiguousarray(np.round(np.array(pk_cov), 6)).tobytes()).hexdigest()[:8]
    covs = []
    for i in range(n_cov):
        t = time.time()
        covs.append(cached(os.path.join(cache_dir, 'cov_%s_%d.npz' % (digest, i)), lambda: pspec.compute_covariance_contribution(int(2e5) + i, pk_cov))[0])
        print("covariance %d/%d: %.0f s" % (i+1, n_cov, time.time()-t), flush=True)
    return np.array(covs)


def close_pairs(data, rand, alpha, theta_cut, k_edges, k_theory, lmax, cache_dir, nthreads=1, dr=0.2):
    """Contribution of the pairs closer than theta_cut [deg] to the numerator, the Fisher matrix and the theory matrix.

    The pair counts are binned in separation with width dr [Mpc/h] and cached."""
    radius_d, radius_r = np.linalg.norm(data['pos'], axis=1), np.linalg.norm(rand['pos'], axis=1)
    r_max = max(radius_d.max(), radius_r.max()) - min(radius_d.min(), radius_r.min())
    r_edges = dr*np.arange(int(np.ceil((r_max + 2.0*np.radians(theta_cut)*radius_r.max() + 1.0)/dr)) + 1)
    wd, wr = data['w']*data['w_fkp'], rand['w']*rand['w_fkp']
    t = time.time()
    moments_dd, moments_rr, npairs = cached(os.path.join(cache_dir, 'pairs_theta%g_dr%g.npz' % (theta_cut, dr)),
                                            lambda: tc.density_field_moments(data['pos'], wd, rand['pos'], wr, alpha, theta_cut, r_edges, nthreads=nthreads))
    print("pairs closer than %g deg: %d galaxy-galaxy, %d galaxy-random, %d random-random (%.0f s)" % (theta_cut, *npairs, time.time()-t), flush=True)
    r = 0.5*(r_edges[1:] + r_edges[:-1])
    fisher, theory = tc.matrix_corrections(moments_rr, r, k_edges, k_theory, lmax)
    return {'numerator': tc.numerator_correction(moments_dd, r, k_edges, lmax), 'fisher': fisher, 'theory': theory, 'npairs': np.array(npairs)}


def assemble(Pk_num, fishers, theories, shot_num, pspec, fields, close=None, covs=None):
    """Combine numerator, shot noise and Monte Carlo averages into bandpowers and the window matrix.

    covs: output of monte_carlo_covariance; adds the covariance of the bandpowers.

    close: output of close_pairs. Its terms are subtracted from the numerator, the Fisher matrices and the
    theory matrix, whose theory bins it may extend beyond those of the mesh-based matrix."""
    Nk, Nl = pspec.Nk, pspec.Nl
    fisher, theory = fishers.mean(axis=0), theories.mean(axis=0)
    out = {'shot_num': shot_num}
    if close is not None:
        # results with all pairs, for comparison
        out['pk_all_pairs'] = np.linalg.solve(fisher, Pk_num - shot_num).reshape(Nl, Nk)
        out['window_all_pairs'] = np.linalg.solve(fisher, theory)
        out.update(Pk_num_close=close['numerator'], fisher_close=close['fisher'], theory_close=close['theory'], npairs_close=close['npairs'])
        # the mesh-based theory matrix has no entries in the additional theory bins
        nth, nth_ext = theory.shape[1]//Nl, close['theory'].shape[1]//Nl
        theory_ext = np.zeros_like(close['theory'])
        for li in range(Nl):
            theory_ext[:, li*nth_ext:li*nth_ext+nth] = theory[:, li*nth:(li+1)*nth]
        Pk_num, theory = Pk_num - close['numerator'], theory_ext - close['theory']
        fishers = fishers - close['fisher'][None]
        fisher = fishers.mean(axis=0)
    out.update(Pk_num=Pk_num, fisher=fisher, theory=theory)
    inv_fisher = np.linalg.inv(fisher)
    out['window'] = inv_fisher @ theory
    out['pk_shot'] = (inv_fisher @ shot_num).reshape(Nl, Nk)
    out['pk'] = (inv_fisher @ (Pk_num - shot_num)).reshape(Nl, Nk)
    # Monte Carlo uncertainty of the bandpowers from the scatter of the normalization between realizations
    if len(fishers) > 1:
        each = np.array([np.linalg.solve(f, Pk_num - shot_num) for f in fishers])
        out['pk_mc_error'] = (each.std(axis=0, ddof=1)/np.sqrt(len(fishers))).reshape(Nl, Nk)
    # standard windowed FKP estimate for comparison (the window is NOT removed, no pairs are left out; Poisson shot noise subtracted from l=0)
    fisher_ideal = fields['norm']*pspec.compute_fisher_ideal(discreteness_correction=True, Pk_fid=None)
    out['pk_fkp'] = np.linalg.solve(fisher_ideal, Pk_num + (close['numerator'] if close is not None else 0.0)).reshape(Nl, Nk)
    out['pk_fkp'][0] -= fields['P_shot']
    out.update(fisher_ideal=fisher_ideal, fisher_cond=np.linalg.cond(fisher))
    if covs is not None and len(covs):
        # symmetric by construction up to the Monte Carlo noise
        cov_num = covs.mean(axis=0)
        cov_num = 0.5*(cov_num + cov_num.T)
        inv_ideal = np.linalg.inv(fisher_ideal)
        out.update(cov_num=cov_num, cov=inv_fisher @ cov_num @ inv_fisher.T, cov_fkp=inv_ideal @ cov_num @ inv_ideal.T)
    return out


# ---------------------------------------------------------------- command line
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zbin", type=int, choices=range(len(common.ZBINS)),
                        help="index of the redshift bin: " + ", ".join("{}: {}-{}".format(i, lo, hi) for i, (lo, hi) in enumerate(common.ZBINS)))
    parser.add_argument("--cutout", default=common.DEFAULT_CUTOUT,
                        help="subdirectory of FS2_DIR with the catalogue and randoms (default: %(default)s)")
    parser.add_argument("--nrand", type=int, default=30, help="number of random catalogues to use (default: %(default)s)")
    parser.add_argument("--kmin", type=float, default=0.01, help="lower edge of the first k-bin [h/Mpc] (default: %(default)s)")
    parser.add_argument("--kmax", type=float, default=0.41,
                        help="upper edge of the last k-bin [h/Mpc]; the default gives bins centred on 0.02, 0.04, ..., 0.40 (default: %(default)s)")
    parser.add_argument("--dk", type=float, default=0.02, help="width of the k-bins [h/Mpc] (default: %(default)s)")
    parser.add_argument("--lmax", type=int, default=4, choices=[0, 2, 4], help="largest multipole (default: %(default)s)")
    parser.add_argument("--dk-theory", type=float, default=0.001, help="width of the theory k-bins [h/Mpc] (default: %(default)s)")
    parser.add_argument("--theory-margin", type=float, default=0.05,
                        help="range of the theory bins above the last k-bin [h/Mpc] (default: %(default)s)")
    parser.add_argument("--wide-angle", action="store_true", help="include the leading wide-angle terms in the theory matrix")
    parser.add_argument("--no-ric", action="store_true", help="do not model the radial integral constraint")
    parser.add_argument("--dz-ric", type=float, default=0.01,
                        help="width of the redshift bins of the radial integral constraint (default: %(default)s)")
    parser.add_argument("--ric-min-fraction", type=float, default=0.005, metavar="F",
                        help="merge the redshift bins of the radial integral constraint at both ends of the range until each end bin "
                             "holds this share of the randoms; 0 keeps all bins (default: %(default)s)")
    parser.add_argument("--ric-fraction", type=float, default=None, metavar="F",
                        help="share of the measured field in the data that fix the redshift distribution of the randoms "
                             "(default: 1 without --ra-range, else the share of the field in the randoms of the whole catalogue)")
    parser.add_argument("--n-ric-global", type=int, default=4,
                        help="Monte Carlo realizations with the global integral constraint, used if the share is below 1 (default: %(default)s)")
    parser.add_argument("--p0", type=float, default=1.0e4, help="P_FKP of the FKP weights [(Mpc/h)^3] (default: %(default)s)")
    parser.add_argument("--pad", type=float, default=1000.0, help="padding of the box around the sample [Mpc/h] (default: %(default)s)")
    parser.add_argument("--n-fisher", type=int, default=20,
                        help="Monte Carlo realizations for the Fisher and theory matrices; use an even number (default: %(default)s)")
    parser.add_argument("--n-shot", type=int, default=0,
                        help="if > 0, also estimate the shot noise from this many Monte Carlo realizations, as a cross-check of the exact value")
    parser.add_argument("--n-cov", type=int, default=0,
                        help="Monte Carlo realizations for the Gaussian covariance of the bandpowers; needs --pk-cov (default: none)")
    parser.add_argument("--pk-cov", default=None, metavar="FILE",
                        help="multipoles of the clustering signal for the covariance: columns k [h/Mpc], P0, P2, P4 [(Mpc/h)^3], without shot noise, "
                             "covering all wavenumbers of the mesh")
    parser.add_argument("--cov-lmax", type=int, default=None, choices=[0, 2, 4],
                        help="largest multipole of the clustering signal used for the covariance; a smaller one is faster "
                             "(the cost grows with the number of spherical harmonics: 1, 6, 15) (default: --lmax)")
    parser.add_argument("--backend", default="fftw", choices=["fftw", "mkl"], help="FFT backend of PolyBin3D (default: %(default)s)")
    parser.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", os.cpu_count())),
                        help="default: $OMP_NUM_THREADS, or all cores if unset")
    parser.add_argument("--ra-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                        help="only use galaxies and randoms in this RA range [deg]; MIN > MAX for a range through RA = 0 (default: all)")
    parser.add_argument("--assigned", action="store_true",
                        help="measure the galaxies with a fibre (FA_ASSIGNED), with randoms weighted to follow them")
    parser.add_argument("--upweight", action="store_true",
                        help="measure the galaxies with a fibre weighted by FA_WEIGHT, which makes them represent the targets without a fibre "
                             "around them; the randoms are weighted by FA_COMP (not together with --assigned)")
    parser.add_argument("--iip", action="store_true",
                        help="measure the galaxies with a fibre weighted by FA_IIP, the inverse of their probability to get a fibre as measured "
                             "from repeated fibre assignment; the randoms are weighted by FA_REACH (not together with --assigned or --upweight)")
    parser.add_argument("--theta-cut", type=float, default=None, metavar="DEG",
                        help="leave out all pairs with an angular separation below this value [deg] (default: no cut)")
    parser.add_argument("--theta-cut-kmax", type=float, default=2.0,
                        help="with --theta-cut, upper end of the theory bins of the window [h/Mpc] (default: %(default)s)")
    parser.add_argument("--aic-nside", type=int, default=None, metavar="NSIDE",
                        help="impose and model an angular integral constraint in HEALPix pixels of this resolution, e.g. 512 for 0.11 deg (default: none)")
    parser.add_argument("--n-shot-mock", type=int, default=None,
                        help="estimate the shot noise from this many unclustered mocks drawn from the random catalogues after the first --nrand "
                             "(default: 20 with --aic-nside, where the exact expression does not apply; otherwise 0)")
    parser.add_argument("--tag", default=None,
                        help="suffix of the output file names (default: built from --no-ric, --ra-range, --assigned, --upweight, --aic-nside and --theta-cut)")
    args = parser.parse_args(argv)
    if args.assigned + args.upweight + args.iip > 1:
        parser.error("--assigned, --upweight and --iip are three treatments of the galaxies with a fibre; give one of them")
    if args.iip:
        args.upweight = 'iip'     # a weighted sample like --upweight, with other columns (UPWEIGHT_COLUMNS)
    if args.n_cov > 0 and args.pk_cov is None:
        parser.error("--n-cov needs the clustering signal: give --pk-cov")
    return args


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    zmin, zmax = common.ZBINS[args.zbin]
    k_edges = args.kmin + args.dk*np.arange(int(round((args.kmax - args.kmin)/args.dk)) + 1)
    tag = args.tag
    if tag is None:
        tag = ("_noRIC" if args.no_ric else "") + ("" if args.ra_range is None else "_ra%g-%g" % tuple(args.ra_range)) \
            + ("_assigned" if args.assigned else "") + ("_iip" if args.iip else "_upweighted" if args.upweight else "") + ("" if args.aic_nside is None else "_aic%d" % args.aic_nside) \
            + ("" if args.theta_cut is None else "_thetacut%g" % args.theta_cut)

    # catalogues
    data, rand = load_bin(args.cutout, zmin, zmax, args.nrand, args.p0, ra_range=args.ra_range, assigned=args.assigned, upweight=args.upweight)
    z_eff = effective_redshift(rand)
    print("%s, %g <= z < %g: %d galaxies, %d randoms, z_eff = %.3f" % (args.cutout, zmin, zmax, len(data['z']), len(rand['z']), z_eff))

    # mesh
    kmax_grid = k_edges[-1] + args.theory_margin + 2*args.dk_theory
    boxsize, boxcenter, gridsize = box_geometry(data, rand, args.pad, kmax_grid)
    t = time.time()
    fields = paint_fields(data, rand, boxsize, gridsize, boxcenter, nthreads=args.nthreads)
    print("painted data and randoms on a %s mesh: %.0f s" % (gridsize, time.time()-t), flush=True)
    r_edges = None if args.no_ric else radial_edges(zmin, zmax, args.dz_ric)
    args.ric_merged = (0, 0)
    if r_edges is not None and args.ric_min_fraction > 0:
        r_edges, args.ric_merged = merge_sparse_shells(r_edges, rand, args.ric_min_fraction)
        if any(args.ric_merged):
            print("radial integral constraint: %d bins at the low end and %d at the high end hold less than %g of the randoms and are merged "
                  "with their neighbours" % (*args.ric_merged, args.ric_min_fraction))
    if r_edges is not None:
        print("radial integral constraint: %d bins of %.1f-%.1f Mpc/h (cell size %.1f Mpc/h)"
              % (len(r_edges)-1, np.diff(r_edges)[1:-1].min(), np.diff(r_edges)[1:-1].max(), np.max(boxsize/gridsize)))

    # estimator
    base, pspec = setup_estimator(fields, boxsize, gridsize, boxcenter, k_edges, args.lmax, z_eff, r_edges=r_edges,
                                  backend=args.backend, nthreads=args.nthreads, aic_nside=args.aic_nside)
    k_theory = theory_edges(base, k_edges, args.dk_theory, args.theory_margin)
    t = time.time()
    density = fields['density']
    if args.aic_nside is not None:
        import healpy as hp
        bins = pspec.angular_bins_AIC
        print("angular integral constraint: %d pixels of %.3f deg (%.1f Mpc/h at z_eff); %.1f%% of the mask is inside them"
              % (pspec.n_angular_bins_AIC, hp.nside2resol(args.aic_nside, arcmin=True)/60.0, comoving_distance(z_eff)*hp.nside2resol(args.aic_nside),
                 100.0*fields['mask'][bins >= 0].sum()/fields['mask'].sum()))
        density = constrain_angular(pspec, density, fields['density_IC'], fields)
    Pk_num = pspec.Pk_numerator(density)
    print("numerator: %.0f s" % (time.time()-t), flush=True)

    # Monte Carlo terms, cached per configuration (the content of the catalogue files is part of the key)
    files = [common.catalogue_path(args.cutout)] + [common.random_path(args.cutout, i) for i in range(args.nrand)]
    digest = cache_digest(cache_key(args, zmin, zmax, k_edges, k_theory, [file_signature(f, args.assigned, args.upweight) for f in files]))
    outdir = common.output_dir(args.cutout, create=True)
    # the pair counts of the theta-cut are cached next to the Monte Carlo realizations, which do not depend on the cut
    sample_tag = tag if args.theta_cut is None else tag.replace("_thetacut%g" % args.theta_cut, "")
    cache_dir = outdir / "pk_cache" / "z{}-{}{}_{}".format(zmin, zmax, sample_tag, digest)
    fishers, theories, shots = monte_carlo(pspec, fields, str(cache_dir), args.n_fisher, args.n_shot, k_theory, args.lmax, wide_angle=args.wide_angle)

    # the redshifts of the randoms are tied to the data of the whole catalogue: mix with the global integral constraint (see the docstring)
    ric_fraction, fishers_global = 1.0, np.zeros((0,) + fishers.shape[1:])
    if not args.no_ric:
        if args.ric_fraction is not None:
            ric_fraction = args.ric_fraction
        elif args.ra_range is not None:
            ric_fraction = field_fraction(args.cutout, zmin, zmax, args.ra_range, min(args.nrand, 2), args.p0, assigned=args.assigned, upweight=args.upweight)
        if ric_fraction < 1.0 and args.n_ric_global < 1:
            raise SystemExit("--n-ric-global must be at least 1 for a field that holds %.3f of the catalogue (or set --ric-fraction 1)." % ric_fraction)
        if ric_fraction < 1.0:
            n_global = min(args.n_ric_global, args.n_fisher)
            fishers_global, theories_global = monte_carlo_global(pspec, fields, str(cache_dir), n_global, k_theory, args.lmax, wide_angle=args.wide_angle)
            shift_fisher = (1.0 - ric_fraction)*(fishers_global - fishers[:n_global])
            shift_theory = (1.0 - ric_fraction)*(theories_global - theories[:n_global])
            diag = np.sqrt(np.abs(np.diag(fishers.mean(axis=0))))
            scatter = (shift_fisher.std(axis=0, ddof=1)/np.sqrt(n_global)/np.outer(diag, diag)).max() if n_global > 1 else np.nan
            print("radial integral constraint: the field holds %.3f of the catalogue; change of the Fisher matrix from the global constraint, relative to "
                  "its diagonal (first three bins of the monopole): %s; largest Monte Carlo error of the change: %.1e"
                  % (ric_fraction, np.round((np.diag(shift_fisher.mean(axis=0))/diag**2)[:3], 4), scatter))
            fishers, theories = fishers + shift_fisher.mean(axis=0)[None], theories + shift_theory.mean(axis=0)[None]

    # results
    shot_num = shot_numerator(pspec, fields['mask_shot'])
    n_mock = args.n_shot_mock if args.n_shot_mock is not None else (20 if args.aic_nside is not None else 0)
    shot_mocks = np.zeros((0, len(shot_num)))
    if n_mock > 0:
        t = time.time()
        indices = [i for i in range(args.nrand, args.nrand + n_mock) if common.random_path(args.cutout, i).exists()]
        if not indices:
            raise SystemExit("No random catalogue beyond the first %d is available for the shot-noise mocks." % args.nrand)
        rng = np.random.default_rng(20261122)
        mocks = (mock_sample(args.cutout, i, zmin, zmax, args.p0, len(data['z']), rng, ra_range=args.ra_range, assigned=args.assigned, upweight=args.upweight) for i in indices)
        shot_mocks = mock_numerators(pspec, fields, mocks, boxsize, gridsize, boxcenter, nthreads=args.nthreads)
        print("shot noise from %d unclustered mocks (%.0f s); mocks / exact expression without angular constraint (monopole):" % (len(indices), time.time()-t),
              np.round(shot_mocks.mean(axis=0)[:pspec.Nk]/shot_num[:pspec.Nk], 4), flush=True)
        shot_num = shot_mocks.mean(axis=0)
    if args.n_shot > 0:
        print("shot-noise numerator, Monte Carlo / exact (monopole):", np.round(shots.mean(axis=0)[:pspec.Nk]/shot_num[:pspec.Nk], 4))
    close, k_theory_mesh = None, k_theory
    if args.theta_cut is not None:
        dk = args.dk_theory
        k_theory = np.concatenate([k_theory, k_theory[-1] + dk*np.arange(1, int(np.floor((args.theta_cut_kmax - k_theory[-1])/dk + 1e-6)) + 1)])
        close = close_pairs(data, rand, fields['alpha'], args.theta_cut, k_edges, k_theory, args.lmax, str(cache_dir), nthreads=args.nthreads)
        print("close pairs / all pairs in the numerator (monopole):", np.round(close['numerator'][:pspec.Nk]/Pk_num[:pspec.Nk], 4))
    covs = monte_carlo_covariance(pspec, str(cache_dir), args.n_cov, load_pk_cov(args.pk_cov, args.lmax if args.cov_lmax is None else min(args.cov_lmax, args.lmax))) if args.n_cov > 0 else None
    res = assemble(Pk_num, fishers, theories, shot_num, pspec, fields, close=close, covs=covs)
    print("condition number of the Fisher matrix: %.3g" % res['fisher_cond'])
    k_cen = pspec.get_ks()
    name = outdir / "pk_ell_{}-{}{}".format(zmin, zmax, tag)
    np.savez(str(name) + ".npz", k=k_cen, k_edges=k_edges, k_edges_theory=k_theory, k_theory=0.5*(k_theory[1:]+k_theory[:-1]),
             ells=np.arange(0, args.lmax+1, 2), z_eff=z_eff, zmin=zmin, zmax=zmax, P_shot_fkp=fields['P_shot'], norm_fkp=fields['norm'],
             alpha=fields['alpha'], boxsize=boxsize, boxcenter=boxcenter, gridsize=gridsize,
             r_edges_ric=np.array([]) if r_edges is None else r_edges, all_fisher=fishers, all_shot_num=shots,
             ric_fraction=ric_fraction, all_fisher_global=fishers_global,
             theta_cut=np.nan if args.theta_cut is None else args.theta_cut, k_edges_theory_mesh=k_theory_mesh,
             aic_nside=0 if args.aic_nside is None else args.aic_nside, all_shot_mock=shot_mocks,
             all_cov_num=np.zeros((0, len(shot_num), len(shot_num))) if covs is None else covs,
             n_data=len(data['z']), n_rand=len(rand['z']), **res)
    pad_l = lambda p: np.vstack([p, np.zeros((3 - len(p), len(k_cen)))])  # always write three multipoles
    np.savetxt(str(name) + ".dat", np.column_stack([k_cen, *pad_l(res['pk']), *pad_l(res['pk_fkp'])]),
               header="k [h/Mpc], P0, P2, P4 [(Mpc/h)^3] (unwindowed, shot noise subtracted), P0, P2, P4 (windowed FKP, shot noise subtracted)")
    print("Saved {}.dat and .npz ({:.0f} s in total)".format(name, time.time()-t_start))


if __name__ == "__main__":
    main()
