"""Paint particles onto a periodic mesh: triangular-shaped-cloud assignment, interlacing
and deconvolution of the assignment window (the equivalent of nbodykit's
to_mesh(resampler='tsc', interlaced=True, compensated=True), without its dependencies).

The mesh follows the PolyBin3D convention: index i along an axis corresponds to the position
boxcenter + i*cell for i < n/2 and boxcenter + (i-n)*cell otherwise.
"""
import numpy as np
from scipy import fft as sfft


def _tsc(u, weights, n, chunk):
    """Sum TSC kernels at positions u (in units of the cell size) for each set of weights."""
    ncell = int(np.prod(n))
    meshes = [np.zeros(ncell) for _ in weights]
    for start in range(0, len(u), chunk):
        uc = u[start:start+chunk]
        i0 = np.rint(uc).astype(np.int64)        # nearest grid point
        d = uc - i0                              # offset from it, in [-0.5, 0.5]
        # weights of the grid points i0-1, i0, i0+1 along each axis
        w1d = np.stack([0.5*(0.5-d)**2, 0.75-d**2, 0.5*(0.5+d)**2])
        wc = [w[start:start+chunk] for w in weights]
        for a in range(3):
            ia = ((i0[:, 0]+a-1) % n[0])*(n[1]*n[2])
            for b in range(3):
                iab = ia + ((i0[:, 1]+b-1) % n[1])*n[2]
                wab = w1d[a, :, 0]*w1d[b, :, 1]
                for c in range(3):
                    idx = iab + (i0[:, 2]+c-1) % n[2]
                    kern = wab*w1d[c, :, 2]
                    for mesh, w in zip(meshes, wc):
                        mesh += np.bincount(idx, weights=kern*w, minlength=ncell)
    return [mesh.reshape(n) for mesh in meshes]


def paint(positions, weights, boxsize, gridsize, boxcenter, interlaced=True, compensated=True, nthreads=1, chunk=2_000_000):
    """Weighted number density [1/volume] of particles on a periodic mesh.

    positions: (N, 3) array; weights: one (N,) array or a list of them (painted in one pass).
    Returns one (n1, n2, n3) float64 array per set of weights. Their mean is sum(weights)/volume.
    """
    single = not isinstance(weights, (list, tuple))
    wlist = [np.asarray(w, dtype=np.float64) for w in ([weights] if single else weights)]
    n = np.asarray(gridsize, dtype=np.int64)
    boxsize = np.asarray(boxsize, dtype=np.float64)
    cell = boxsize/n
    u = (np.asarray(positions, dtype=np.float64) - np.asarray(boxcenter, dtype=np.float64))/cell

    meshes = _tsc(u, wlist, n, chunk)
    if interlaced or compensated:
        k = [2.*np.pi*np.fft.fftfreq(n[0], d=cell[0]), 2.*np.pi*np.fft.fftfreq(n[1], d=cell[1]), 2.*np.pi*np.fft.rfftfreq(n[2], d=cell[2])]
        shape = [(-1, 1, 1), (1, -1, 1), (1, 1, -1)]
        if interlaced:
            # second mesh sampled half a cell away: aliased images of odd order cancel in the average
            shifted = _tsc(u - 0.5, wlist, n, chunk)
            phase = [np.exp(-0.5j*k[i]*cell[i]).reshape(shape[i]) for i in range(3)]
        if compensated:
            window = [(np.sinc(k[i]*cell[i]/(2.*np.pi))**3).reshape(shape[i]) for i in range(3)]
        for i in range(len(meshes)):
            ck = sfft.rfftn(meshes[i], workers=nthreads)
            if interlaced:
                ck2 = sfft.rfftn(shifted[i], workers=nthreads)
                ck2 *= phase[0]; ck2 *= phase[1]; ck2 *= phase[2]
                ck += ck2; ck *= 0.5
                shifted[i] = None
            if compensated:
                ck /= window[0]; ck /= window[1]; ck /= window[2]
            meshes[i] = sfft.irfftn(ck, s=tuple(n), workers=nthreads)
    meshes = [np.ascontiguousarray(mesh/cell.prod(), dtype=np.float64) for mesh in meshes]
    return meshes[0] if single else meshes
