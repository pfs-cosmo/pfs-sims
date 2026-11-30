"""Removal of close pairs (theta-cut) from the power spectrum estimator of scripts/measure_pk.py.

Fibre assignment loses pairs of galaxies that are close on the sky. With a theta-cut, all pairs
with angular separation below theta_cut are left out of the estimator, whatever their radial
separation, and the same pairs are left out of its expectation value.

For the trivial weighting of measure_pk.py (S^-1 = 1, FKP weights in the fields) the numerator of
the estimator is a sum over pairs of particles of the density field d = galaxies - alpha*randoms,

    q[l,b] = Sum_{pairs a<b} W_a W_b (-1)^(l/2) L_l(mu) I_lb(r) + (a = b terms: shot noise),
    I_lb(r) = Int_{k in bin b} dk k^2 j_l(k r) / (2 pi^2),

with r the separation of the pair and mu the cosine of its angle to the line of sight. Its
expectation is the same sum over pairs of randoms with the correlation function inserted,

    <q[l,b]> = Sum_{l',c} G[lb, l'c] P_l'(k_c),
    G[lb, l'c] = Sum_{pairs of randoms} W_a W_b (-1)^((l+l')/2) L_l(mu) L_l'(mu) I_lb(r) I_l'c(r),

and the normalisation F is G with the wide k-bins on both sides. (PolyBin3D's numerator of
multipole l carries no factor 2l+1; tests/validate_theta_cut.py checks these expressions against
its FFT-based numerator, F and G.) The part of each sum from pairs
closer than theta_cut is computed here from pair counts and subtracted from the FFT-based
quantities of PolyBin3D:

    moments = pair_moments(...)                     # Sum W_a W_b mu^(2n) in bins of r, close pairs only
    q_close = numerator_correction(...)
    F_close, G_close = matrix_corrections(...)

Because these are sums over pairs and not over a mesh, the theory bins of G_close can reach
wavenumbers far beyond the Nyquist frequency of the mesh. That is needed: leaving out a thin
needle along the line of sight couples the bandpowers to the power at k ~ 1/(theta_cut * distance).

The radial integral constraint is not included in G_close. It changes the expectation of the
removed pairs only through the average of the correlation function over whole redshift shells,
which is a small part of an already small term.
"""
import multiprocessing

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import spherical_jn

# Legendre polynomials of even order as polynomials in mu^2: L_l(mu) = Sum_n LEGENDRE[l][n] mu^(2n)
LEGENDRE = {0: np.array([1.0]), 2: np.array([-0.5, 1.5]), 4: np.array([3.0, -30.0, 35.0])/8.0}
NMOMENTS = 5   # mu^0 ... mu^8, enough for products of two Legendre polynomials up to l = 4


# ---------------------------------------------------------------- pair counts
_shared = {}


def _count_chunk(bounds):
    """Moments of the pairs between points lo..hi of the first set and all points of the second set."""
    lo, hi = bounds
    pos1, w1, pos2, w2 = _shared['pos1'], _shared['w1'], _shared['pos2'], _shared['w2']
    order, r_edges = _shared['order'], _shared['r_edges']
    idx = order[lo:hi]
    pairs = cKDTree(_shared['unit1'][idx]).sparse_distance_matrix(_shared['tree2'], _shared['chord'], output_type='ndarray')
    i, j = idx[pairs['i']], pairs['j']
    if _shared['auto']:
        keep = i < j                      # each pair once, no self-pairs
        i, j = i[keep], j[keep]
    sep = pos1[i] - pos2[j]
    r = np.sqrt(np.einsum('ij,ij->i', sep, sep))
    mid = pos1[i] + pos2[j]               # line of sight: direction to the midpoint of the pair
    with np.errstate(invalid='ignore', divide='ignore'):
        mu2 = np.einsum('ij,ij->i', sep, mid)**2/(r**2*np.einsum('ij,ij->i', mid, mid))
    mu2[r == 0.0] = 0.0
    ibin = np.searchsorted(r_edges, r, side='right') - 1
    inside = ibin < len(r_edges) - 1
    ibin, mu2, weight = ibin[inside], mu2[inside], (w1[i]*w2[j])[inside]
    out = np.zeros((len(r_edges) - 1, NMOMENTS))
    for n in range(NMOMENTS):
        out[:, n] = np.bincount(ibin, weights=weight, minlength=len(r_edges) - 1)
        weight = weight*mu2
    return out, len(i)


def pair_moments(pos1, w1, pos2=None, w2=None, theta_max=0.05, r_edges=None, nthreads=1, pairs_per_chunk=3.0e6):
    """Weighted moments of the pairs with angular separation below theta_max [deg] as seen from the origin.

    pos1, pos2: positions [Mpc/h], shape (N, 3); w1, w2: weights. Without pos2 the pairs of the
    first set with itself are counted, each pair once. Returns (moments, npairs), where
    moments[i, n] = Sum_pairs w_a w_b mu^(2n) for the pairs whose separation r lies in bin i of
    r_edges, and mu is the cosine of the angle between the separation and the direction to the
    midpoint of the pair.
    """
    auto = pos2 is None
    if auto:
        pos2, w2 = pos1, w1
    pos1, pos2 = np.ascontiguousarray(pos1, dtype=np.float64), np.ascontiguousarray(pos2, dtype=np.float64)
    unit1 = pos1/np.linalg.norm(pos1, axis=1)[:, None]
    unit2 = unit1 if auto else pos2/np.linalg.norm(pos2, axis=1)[:, None]
    chord = 2.0*np.sin(0.5*np.radians(theta_max))
    # chunks of points that are neighbours on the sky, sized for a roughly constant number of pairs
    order = np.lexsort((unit1[:, 2], np.floor(np.arctan2(unit1[:, 1], unit1[:, 0])/np.radians(max(2.0*theta_max, 0.5)))))
    solid_angle = 4.0*np.pi*len(np.unique(np.floor(np.degrees(np.arcsin(unit2[:, 2]))).astype(np.int64)*1000
                                           + np.floor(np.degrees(np.arctan2(unit2[:, 1], unit2[:, 0]))).astype(np.int64)))/41253.0
    neighbours = max(len(pos2)*np.pi*np.radians(theta_max)**2/max(solid_angle, 1e-6), 1.0)
    chunk = int(np.clip(pairs_per_chunk/neighbours, 1000, 2000000))
    bounds = [(lo, min(lo + chunk, len(pos1))) for lo in range(0, len(pos1), chunk)]

    _shared.update(pos1=pos1, w1=np.asarray(w1, dtype=np.float64), pos2=pos2, w2=np.asarray(w2, dtype=np.float64), unit1=unit1,
                   tree2=cKDTree(unit2), chord=chord, order=order, r_edges=np.asarray(r_edges, dtype=np.float64), auto=auto)
    try:
        if nthreads > 1 and len(bounds) > 1:
            # forked workers share the arrays and the tree of the parent process
            with multiprocessing.get_context('fork').Pool(min(nthreads, len(bounds))) as pool:
                results = pool.map(_count_chunk, bounds, chunksize=1)
        else:
            results = [_count_chunk(b) for b in bounds]
    finally:
        _shared.clear()
    return sum(r[0] for r in results), sum(r[1] for r in results)


def density_field_moments(data_pos, data_w, rand_pos, rand_w, alpha, theta_max, r_edges, nthreads=1):
    """Close-pair moments of the field d = galaxies - alpha*randoms, and of the randoms alone.

    Returns (moments_dd, moments_rr, npairs): moments_dd holds the pairs of d (galaxy-galaxy, minus
    galaxy-random, plus random-random); moments_rr = alpha^2 * random-random pairs is the pair
    density of the survey; npairs = numbers of galaxy-galaxy, galaxy-random and random-random pairs."""
    dd, n_dd = pair_moments(data_pos, data_w, theta_max=theta_max, r_edges=r_edges, nthreads=nthreads)
    dr, n_dr = pair_moments(data_pos, data_w, rand_pos, alpha*rand_w, theta_max=theta_max, r_edges=r_edges, nthreads=nthreads)
    rr, n_rr = pair_moments(rand_pos, alpha*rand_w, theta_max=theta_max, r_edges=r_edges, nthreads=nthreads)
    return dd - dr + rr, rr, (n_dd, n_dr, n_rr)


# ---------------------------------------------------------------- kernels
def bin_kernels(k_edges, r, ells, block=200):
    """I[l, b, i] = Int_{k_edges[b]}^{k_edges[b+1]} dk k^2 j_l(k r_i) / (2 pi^2), by Gauss-Legendre quadrature."""
    k_edges, r = np.asarray(k_edges, dtype=np.float64), np.asarray(r, dtype=np.float64)
    width = np.diff(k_edges)
    # enough nodes for the oscillations of j_l(k r) across the widest bin at the largest separation
    nquad = int(np.clip(np.ceil(2.0*width.max()*r.max()/np.pi) + 4, 6, 400))
    x, wq = np.polynomial.legendre.leggauss(nquad)
    out = np.zeros((len(ells), len(width), len(r)))
    for lo in range(0, len(width), block):
        sl = slice(lo, min(lo + block, len(width)))
        k = 0.5*(k_edges[:-1][sl, None] + k_edges[1:][sl, None]) + 0.5*width[sl, None]*x[None, :]       # (bins, nodes)
        wk = 0.5*width[sl, None]*wq[None, :]*k**2/(2.0*np.pi**2)
        for il, ell in enumerate(ells):
            out[il, sl] = np.einsum('bq,bqi->bi', wk, spherical_jn(ell, k[:, :, None]*r[None, None, :]))
    return out


def legendre_moments(moments, ell, ell2=None):
    """Sum_pairs W_a W_b L_ell(mu) [L_ell2(mu)] in each r-bin, from the moments in powers of mu^2."""
    coeff = LEGENDRE[ell] if ell2 is None else np.convolve(LEGENDRE[ell], LEGENDRE[ell2])
    return moments[:, :len(coeff)] @ coeff


def numerator_correction(moments_dd, r, k_edges, lmax):
    """Contribution of the counted pairs to the numerator of the estimator, in the layout of PolyBin3D
    (the multipoles l = 0, 2, .. one after the other, each with len(k_edges) - 1 bins)."""
    ells = np.arange(0, lmax + 1, 2)
    kern = bin_kernels(k_edges, r, ells)
    return np.concatenate([(-1)**(ell//2)*kern[il] @ legendre_moments(moments_dd, ell) for il, ell in enumerate(ells)])


def matrix_corrections(moments_rr, r, k_edges, k_edges_theory, lmax, lmax_theory=None):
    """Contribution of the counted pairs to the normalisation F and to the theory matrix G.

    F_close has shape (Nl*Nk, Nl*Nk) and G_close (Nl*Nk, Nl_theory*Nk_theory), with the theory bins
    given by k_edges_theory; subtract them from the matrices of all pairs."""
    lmax_theory = lmax if lmax_theory is None else lmax_theory
    ells, ells_th = np.arange(0, lmax + 1, 2), np.arange(0, lmax_theory + 1, 2)
    used = np.flatnonzero(np.abs(moments_rr).sum(axis=1) > 0)         # r-bins that contain pairs
    r, moments_rr = np.asarray(r)[used], moments_rr[used]
    kern = bin_kernels(k_edges, r, ells)
    kern_th = bin_kernels(k_edges_theory, r, ells_th)
    Nk, Nth = len(k_edges) - 1, len(k_edges_theory) - 1
    F = np.zeros((len(ells)*Nk, len(ells)*Nk))
    G = np.zeros((len(ells)*Nk, len(ells_th)*Nth))
    for il, ell in enumerate(ells):
        for jl, ell2 in enumerate(ells_th):
            # (-1)^((l+l')/2) Sum_r I_lb(r) I_l'c(r) Sum_pairs W W L_l L_l'
            left = (-1)**((ell + ell2)//2)*kern[il]*legendre_moments(moments_rr, ell, ell2)[None, :]
            G[il*Nk:(il+1)*Nk, jl*Nth:(jl+1)*Nth] = left @ kern_th[jl].T
            if ell2 <= lmax:
                F[il*Nk:(il+1)*Nk, jl*Nk:(jl+1)*Nk] = left @ kern[jl].T
    return F, G
