"""Sums over pairs and triplets of catalogue points for scripts/calc_xi.py: multipoles from (s, mu) bins, the
pairs removed by a theta-cut, and the radial integral constraint of the Landy-Szalay estimator.

All (s, mu) arrays here are folded in mu: bin i covers mu_edges[i] <= |mu| < mu_edges[i+1] with mu_edges from
0 to 1, and mu is the cosine of the angle between the separation and the direction to the midpoint of the pair.

Radial integral constraint
--------------------------
The randoms take their redshifts from the data of the whole catalogue, so in every redshift shell their number
follows the data, and each measured region is normalized to its own totals. To first order the estimator then
sees, at a point x of the measured region in shell j,

    delta_hat(x) = delta(x) - Sum_c a_c(x) Delta_c,        a_j'(x) = [j' = j] - g_j',   a_0(x) = 1,

where Delta_j' is the mean density contrast of shell j' over the whole catalogue (weights of the randoms without
FKP weights), Delta_0 the mean over the measured region (with FKP weights) and g_j' the fraction of the weight of
the region in shell j'. The term a_0 Delta_0 alone is the usual integral constraint of a region normalized to its
own mean, which randoms with the true selection function also have. The expectation of the Landy-Szalay estimate in a bin of (s, mu) is therefore

    <xi_hat> = xi - [2 Sum_pairs W_x W_y a_c(x) <Delta_c delta(y)> - Sum_pairs W_x W_y a_c(x) a_c'(y) <Delta_c Delta_c'>] / RR,

and each bracket is linear in the correlation function: <Delta_c delta(y)> is the average of xi(x', y) over the
points x' of shell c, and <Delta_c Delta_c'> the average over pairs of points of two shells. ric_response
evaluates these sums on subsamples of the randoms for a correlation function that is 1 for one multipole in
one bin of separation and 0 elsewhere ("theory bins"), which gives the matrix of the constraint:

    <xi_hat(s, mu)> = xi(s, mu) - Sum_{l', t} response[(s, mu), (l', t)] xi_l'(s_t).

The shot noise of the shell means (a random has the redshift of one particular galaxy) is not included; it
changes the multipoles by less than a percent of the clustering term.
"""
import contextlib
import multiprocessing

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import legendre


# ---------------------------------------------------------------- multipoles
def legendre_weights(mu_edges, ells):
    """(2l+1) Int_bin L_l(mu) dmu and the average of L_l over each bin, both of shape (len(ells), n_mu)."""
    mu_edges = np.asarray(mu_edges, dtype=np.float64)
    integral = np.array([np.diff(legendre(ell).integ()(mu_edges)) for ell in ells])
    return (2*np.asarray(ells)[:, None] + 1)*integral, integral/np.diff(mu_edges)


def project_to_multipoles(corr, valid, mu_edges, ells):
    """Multipoles of corr[s, mu, ...] from the bins with valid[s, mu], as pycorr does with ignore_nan:
    xi_l(s) = Sum_valid corr (2l+1) Int_bin L_l dmu / Sum_valid dmu. Returns an array of shape (len(ells), n_s, ...);
    separations without any valid bin give NaN."""
    weights, _ = legendre_weights(mu_edges, ells)
    norm = (np.diff(mu_edges)*valid).sum(axis=1)
    corr = np.where(valid.reshape(valid.shape + (1,)*(corr.ndim - 2)), corr, 0.0)
    out = np.einsum('lm,sm...->ls...', weights, corr)
    with np.errstate(invalid='ignore', divide='ignore'):
        return out/norm.reshape((1, -1) + (1,)*(corr.ndim - 2))


def multipole_coupling(valid, mu_edges, ells):
    """K[s, l, l']: multipole l measured from the valid bins for a correlation function that is the Legendre
    polynomial l'. The identity where all bins are valid (up to the width of the bins)."""
    _, average = legendre_weights(mu_edges, ells)
    return np.moveaxis(project_to_multipoles(np.broadcast_to(average.T[None], valid.shape + (len(ells),)), valid, mu_edges, ells), 0, 1)


# ---------------------------------------------------------------- shared helpers
_shared = {}


def _single_thread_blas():
    """Keep the linear algebra of a worker process on one thread."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except ImportError:
        return contextlib.nullcontext()


def _run(func, tasks, nthreads):
    """Sum of func over the tasks; forked workers share the arrays and trees of the parent process."""
    total = None
    if nthreads > 1 and len(tasks) > 1:
        with multiprocessing.get_context('fork').Pool(min(nthreads, len(tasks))) as pool:
            for out in pool.imap_unordered(func, tasks, chunksize=1):
                total = out if total is None else [a + b for a, b in zip(total, out)]
    else:
        for task in tasks:
            out = func(task)
            total = out if total is None else [a + b for a, b in zip(total, out)]
    return total


def _separation(pos1, pos2):
    """Separation s and mu^2 of pairs of points (line of sight: direction to the midpoint)."""
    sep = pos1 - pos2
    mid = pos1 + pos2
    s2 = np.einsum('ij,ij->i', sep, sep)
    with np.errstate(invalid='ignore', divide='ignore'):
        mu2 = np.einsum('ij,ij->i', sep, mid)**2/(s2*np.einsum('ij,ij->i', mid, mid))
    mu2[s2 == 0.0] = 0.0
    return np.sqrt(s2), np.minimum(mu2, 1.0)


def _smu_index(s, mu2, s_edges, mu_edges):
    """Flat index of the (s, |mu|) bin of each pair and the pairs inside the binning."""
    i_s = np.searchsorted(s_edges, s, side='right') - 1
    i_mu = np.minimum(np.searchsorted(mu_edges, np.sqrt(mu2), side='right') - 1, len(mu_edges) - 2)
    inside = (i_s >= 0) & (i_s < len(s_edges) - 1)
    return i_s*(len(mu_edges) - 1) + i_mu, inside


# ---------------------------------------------------------------- close pairs
def _close_chunk(bounds):
    lo, hi = bounds
    idx = _shared['order'][lo:hi]
    pairs = cKDTree(_shared['unit1'][idx]).sparse_distance_matrix(_shared['tree2'], _shared['chord'], output_type='ndarray')
    i, j = idx[pairs['i']], pairs['j']
    if _shared['auto']:
        keep = i != j
        i, j = i[keep], j[keep]
    s, mu2 = _separation(_shared['pos1'][i], _shared['pos2'][j])
    index, inside = _smu_index(s, mu2, _shared['s_edges'], _shared['mu_edges'])
    nbins = (len(_shared['s_edges']) - 1)*(len(_shared['mu_edges']) - 1)
    return [np.bincount(index[inside], weights=(_shared['w1'][i]*_shared['w2'][j])[inside], minlength=nbins), np.array(float(len(i)))]


def close_pair_counts(pos1, w1, pos2=None, w2=None, theta_max=0.05, s_edges=None, mu_edges=None, nthreads=1, chunk=20000):
    """Weighted counts in (s, |mu|) bins of the pairs with an angular separation below theta_max [deg] as seen
    from the origin. Without pos2: the pairs of the first set with itself, each counted in both orders (as
    pycorr does). Returns (counts[s, mu], number of pairs)."""
    auto = pos2 is None
    if auto:
        pos2, w2 = pos1, w1
    pos1, pos2 = np.ascontiguousarray(pos1, dtype=np.float64), np.ascontiguousarray(pos2, dtype=np.float64)
    unit1 = pos1/np.linalg.norm(pos1, axis=1)[:, None]
    unit2 = unit1 if auto else pos2/np.linalg.norm(pos2, axis=1)[:, None]
    # chunks of points that are neighbours on the sky
    order = np.lexsort((unit1[:, 2], np.floor(np.arctan2(unit1[:, 1], unit1[:, 0])/np.radians(0.5))))
    bounds = [(lo, min(lo + chunk, len(pos1))) for lo in range(0, len(pos1), chunk)]
    _shared.update(pos1=pos1, w1=np.asarray(w1, dtype=np.float64), pos2=pos2, w2=np.asarray(w2, dtype=np.float64), unit1=unit1,
                   tree2=cKDTree(unit2), chord=2.0*np.sin(0.5*np.radians(theta_max)), order=order, auto=auto,
                   s_edges=np.asarray(s_edges, dtype=np.float64), mu_edges=np.asarray(mu_edges, dtype=np.float64))
    try:
        counts, npairs = _run(_close_chunk, bounds, nthreads)
    finally:
        _shared.clear()
    return counts.reshape(len(s_edges) - 1, len(mu_edges) - 1), int(npairs)


# ---------------------------------------------------------------- radial integral constraint
def _ric_block(bounds, sub=32):
    """Triplet sums for the points lo..hi of the y sample: (T1, RR by shells, E)."""
    S = _shared
    n_shell, n_m, n_t, n_l = S['n_shell'], S['n_m'], len(S['t_edges']) - 1, len(S['ells'])
    n_c, n_b = n_shell + 1, n_l*n_t
    T1, RR, E = np.zeros((n_m, n_b)), np.zeros((n_shell, n_shell, n_m)), np.zeros((n_c, n_c, n_b))
    with _single_thread_blas():
        for lo in range(bounds[0], bounds[1], sub):
            sl = slice(lo, min(lo + sub, bounds[1]))
            y, n_y = S['y_pos'][sl], len(S['y_pos'][sl])
            # averages of each basis function over the points of every constraint: G[y, c, (l', t)]
            pairs = cKDTree(y).sparse_distance_matrix(S['c_tree'], S['t_edges'][-1], output_type='ndarray')
            i, j = pairs['i'], pairs['j']
            s, mu2 = _separation(y[i], S['c_pos'][j])
            t = np.searchsorted(S['t_edges'], s, side='right') - 1
            keep = (t >= 0) & (t < n_t)
            i, j, t, mu2 = i[keep], j[keep], t[keep], mu2[keep]
            index_shell, index_region = (i*n_c + S['c_shell'][j] + 1)*n_t + t, i*n_c*n_t + t
            G = np.empty((n_l, n_y*n_c*n_t))
            for k, ell in enumerate(S['ells']):
                poly = np.polyval(legendre(ell).coeffs, np.sqrt(mu2)) if ell else 1.0
                G[k] = np.bincount(index_shell, weights=S['c_u'][j]*poly, minlength=n_y*n_c*n_t) \
                    + np.bincount(index_region, weights=S['c_u0'][j]*poly, minlength=n_y*n_c*n_t)
            G = np.moveaxis(G.reshape(n_l, n_y, n_c, n_t), 0, 2).reshape(n_y, n_c, n_b)
            # correlations between the constraints
            for k in range(n_y):
                E[S['y_shell'][sl][k] + 1] += S['y_v'][sl][k]*G[k]
            E[0] += np.einsum('y,ycb->cb', S['y_v0'][sl], G)
            # pairs of the measured region, by the shell of the second point: H[y, shell, (s, mu)]
            sel = np.flatnonzero(S['y_inside'][sl])
            if len(sel) == 0:
                continue
            y = y[sel]
            pairs = cKDTree(y).sparse_distance_matrix(S['x_tree'], S['s_edges'][-1], output_type='ndarray')
            i, j = pairs['i'], pairs['j']
            s, mu2 = _separation(y[i], S['x_pos'][j])
            index, keep = _smu_index(s, mu2, S['s_edges'], S['mu_edges'])
            if S['cos_cut'] is not None:
                keep &= np.einsum('ij,ij->i', S['y_unit'][sl][sel][i], S['x_unit'][j]) <= S['cos_cut']
            i, j, index = i[keep], j[keep], index[keep]
            H = np.bincount((i*n_shell + S['x_shell'][j])*n_m + index, weights=S['x_w'][j], minlength=len(sel)*n_shell*n_m)
            H = H.reshape(len(sel), n_shell, n_m)*S['y_w'][sl][sel][:, None, None]
            T1 += H.reshape(-1, n_m).T @ np.einsum('ic,ycb->yib', S['A'], G[sel]).reshape(-1, n_b)
            for k, shell in enumerate(S['y_shell'][sl][sel]):
                RR[shell] += H[k]
    return [T1, RR, E]


def ric_response(rand, inside, z_edges, s_edges, mu_edges, t_edges, ells=(0, 2, 4), theta_cut=None,
                 n_y=40000, n_x=600000, n_c=300000, nthreads=1, seed=0, shells=True):
    """Matrix of the radial integral constraint for the Landy-Szalay estimate in bins of (s, |mu|).

    rand: randoms of the whole catalogue in the redshift bin (dict with 'pos' [Mpc/h], 'z', 'w', 'w_fkp'), over
        which the redshift distribution was tied to the data.
    inside: boolean array, the randoms of the measured region.
    z_edges: edges of the redshift shells of the constraint.
    s_edges, mu_edges: bins of the estimate (mu_edges from 0 to 1).
    t_edges: edges of the theory bins in separation [Mpc/h]; pairs beyond the last edge are left out.
    theta_cut: pairs of the estimate closer than this angle [deg] are left out.
    n_y, n_x, n_c: sizes of the three disjoint subsamples of the randoms: points y of the whole catalogue around
        which the sums are done, points x of the measured region paired with them, points x' of the whole catalogue
        that sample the shells.
    shells: False gives the constraint of randoms whose redshifts are not tied to the data: only the normalization
        of the measured region to its own mean (the usual integral constraint).

    Returns a dict with
        response[(s, mu), (l', t)]: see the module docstring; bins of (s, mu) without pairs in the subsample are NaN
        rr[s, mu]: weighted pairs of the subsample
        enclosed[s, mu]: the response to xi = 1 in all theory bins, i.e. the part of the constraint from separations
            below t_edges[-1] (1 if they hold all pairs of the catalogue)
        fraction: share of the measured region in the weight of the shells.
    """
    rng = np.random.default_rng(seed)
    z, pair_w, ic_w = rand['z'], rand['w']*rand['w_fkp'], rand['w']
    n_shell = len(z_edges) - 1
    shell = np.clip(np.searchsorted(z_edges, z, side='right') - 1, 0, n_shell - 1)
    part = np.arange(len(z)) % 3

    def draw(candidates, n):
        return np.sort(rng.choice(candidates, min(n, len(candidates)), replace=False))

    iy, ix, ic = draw(np.flatnonzero(part == 0), n_y), draw(np.flatnonzero((part == 1) & inside), n_x), draw(np.flatnonzero(part == 2), n_c)
    # the y sample in an order that keeps neighbours on the sky together
    unit = rand['pos'][iy]/np.linalg.norm(rand['pos'][iy], axis=1)[:, None]
    iy = iy[np.lexsort((unit[:, 2], np.floor(np.arctan2(unit[:, 1], unit[:, 0])/np.radians(0.5))))]

    def normalized(weight, groups, n):
        return weight/np.bincount(groups, weights=weight, minlength=n)[groups]

    # weights of the regional mean (FKP weighted, measured region only)
    region = lambda index: pair_w[index]*inside[index]/np.sum(pair_w[index]*inside[index])
    g = np.bincount(shell[inside], weights=pair_w[inside], minlength=n_shell)/pair_w[inside].sum()
    A = np.concatenate([np.ones((n_shell, 1)), (np.eye(n_shell) - g[None, :]) if shells else np.zeros((n_shell, n_shell))], axis=1)
    y_pos, x_pos, c_pos = (np.ascontiguousarray(rand['pos'][index], dtype=np.float64) for index in (iy, ix, ic))
    _shared.update(n_shell=n_shell, n_m=(len(s_edges) - 1)*(len(mu_edges) - 1), ells=tuple(ells), A=A,
                   s_edges=np.asarray(s_edges, dtype=np.float64), mu_edges=np.asarray(mu_edges, dtype=np.float64), t_edges=np.asarray(t_edges, dtype=np.float64),
                   cos_cut=None if theta_cut is None else np.cos(np.radians(theta_cut)),
                   y_pos=y_pos, y_unit=y_pos/np.linalg.norm(y_pos, axis=1)[:, None], y_shell=shell[iy], y_inside=inside[iy], y_w=pair_w[iy],
                   y_v=normalized(ic_w[iy], shell[iy], n_shell), y_v0=region(iy),
                   x_pos=x_pos, x_unit=x_pos/np.linalg.norm(x_pos, axis=1)[:, None], x_shell=shell[ix], x_w=pair_w[ix], x_tree=cKDTree(x_pos),
                   c_pos=c_pos, c_shell=shell[ic], c_u=normalized(ic_w[ic], shell[ic], n_shell), c_u0=region(ic), c_tree=cKDTree(c_pos))
    block = 256
    try:
        T1, RR, E = _run(_ric_block, [(lo, min(lo + block, len(iy))) for lo in range(0, len(iy), block)], nthreads)
    finally:
        _shared.clear()
    E = 0.5*(E + np.swapaxes(E, 0, 1))
    E_pairs = np.einsum('ic,jd,cdb->ijb', A, A, E)
    rr = RR.sum(axis=(0, 1))
    numerator = 2.0*T1 - np.einsum('ijm,ijb->mb', RR, E_pairs)
    with np.errstate(invalid='ignore', divide='ignore'):
        response = numerator/rr[:, None]
    shape = (len(s_edges) - 1, len(mu_edges) - 1)
    n_t = len(t_edges) - 1
    response = response.reshape(shape + (len(ells), n_t))
    weight = np.bincount(shell, weights=ic_w, minlength=n_shell)
    return {'response': response, 'rr': rr.reshape(shape), 'enclosed': response[:, :, 0, :].sum(axis=-1),
            'fraction': np.bincount(shell[inside], weights=ic_w[inside], minlength=n_shell).sum()/weight.sum(),
            'n_y': len(iy), 'n_y_inside': int(inside[iy].sum()), 'n_x': len(ix), 'n_c': len(ic)}


def fill_along_mu(array, valid):
    """Copy of array[s, mu, ...] in which the bins that are not valid take the value of the nearest valid mu bin
    of the same separation (NaN if there is none)."""
    out = np.array(array, dtype=np.float64)
    n_mu = valid.shape[1]
    for i_s in range(valid.shape[0]):
        good = np.flatnonzero(valid[i_s])
        if len(good) == 0:
            out[i_s] = np.nan
            continue
        nearest = good[np.abs(np.arange(n_mu)[:, None] - good[None, :]).argmin(axis=1)]
        out[i_s] = out[i_s, nearest]
    return out
