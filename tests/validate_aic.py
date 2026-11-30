"""End-to-end check of the angular integral constraint of scripts/measure_pk.py (--aic-nside).

  python tests/validate_aic.py mocks WORKDIR NMOCK [NMC]
  python tests/validate_aic.py report WORKDIR

Mocks with a power spectrum known at all k (a Poisson process of pairs, as in validate_theta_cut.py)
in a 10 x 10 deg patch at 1.2 < z < 1.5. Each mock is measured four ways:

  plain            the mock as it is, without and with the angular constraint;
  modulated        after thinning it with a completeness that varies across the sky and is unknown to
                   the analysis (one value per 0.46 deg pixel, between 1 - AMPLITUDE and 1), without
                   and with the constraint.

Expected: without the constraint the modulation adds power at low k; with it the bandpowers of the
plain and of the modulated mocks agree with window @ P, the window being the one with the constraint.
What the constraint cannot remove is the second-order effect of the modulation: the signal of a pixel
scales with its completeness c, which raises the amplitude by <c^2>/<c>^2 (0.75% here).
"""
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mode, work = sys.argv[1], os.path.abspath(sys.argv[2])
os.makedirs(work, exist_ok=True)
os.environ["FS2_PFS_DIR"] = os.path.join(work, "FS2_PFS")          # before scripts/common.py is imported
sys.path.insert(0, os.path.join(REPO, "scripts"))
import healpy as hp                 # noqa: E402
from astropy.table import Table     # noqa: E402
import common                       # noqa: E402
import measure_pk as mp             # noqa: E402

NTHREADS = int(os.environ.get("OMP_NUM_THREADS", 12))
ZMIN, ZMAX, RA, DEC = 1.2, 1.5, (150.0, 160.0), (10.0, 20.0)
NBAR, SIGMA, NSHOT, P0, PAD, LMAX, DZ = 5.0e-4, 3.0, 30, 1.0e4, 1000.0, 4, 0.01
NRAND = int(os.environ.get("AIC_TEST_NRAND", 10))        # number of random catalogues per mock (each as large as the mock)
K_EDGES = 0.03 + 0.02*np.arange(14)
DK_TH, MARGIN = 0.002, 0.05
MOD_NSIDE, AMPLITUDE = 128, 0.3
AIC_NSIDE = int(os.environ.get("AIC_TEST_NSIDE", 256))   # 256: pixels of 0.23 deg, about 1.2 mesh cells wide here; 512: half a cell
cutout = lambda i, kind="plain": "aicmock%03d_%s" % (i, kind)
variants = [(kind, aic) for kind in ("plain", "modulated") for aic in (False, True)]
mp.comoving_distance(1.0)
completeness = 1.0 - AMPLITUDE*np.random.default_rng(99).random(hp.nside2npix(MOD_NSIDE))   # the same sky pattern for every mock


def make_mock(i):
    gen = np.random.default_rng(7000 + i)
    ra, dec, z = np.meshgrid(np.radians(np.linspace(*RA, 20)), np.radians(np.linspace(*DEC, 20)), [ZMIN, ZMAX], indexing='ij')
    chi = mp.comoving_distance(z)
    corners = np.stack([chi*np.cos(dec)*np.cos(ra), chi*np.cos(dec)*np.sin(ra), chi*np.sin(dec)], -1).reshape(-1, 3)
    lo, hi = corners.min(0) - 6*SIGMA, corners.max(0) + 6*SIGMA
    parents = gen.uniform(lo, hi, (gen.poisson(0.5*NBAR*np.prod(hi - lo)), 3))
    pos = np.concatenate([parents + gen.normal(0.0, SIGMA, parents.shape) for member in range(2)])
    chi = np.linalg.norm(pos, axis=1)
    z = np.interp(chi, mp._CHI_TABLE, mp._Z_TABLE)
    ra, dec = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360.0, np.degrees(np.arcsin(pos[:, 2]/chi))
    keep = (ra > RA[0]) & (ra < RA[1]) & (dec > DEC[0]) & (dec < DEC[1]) & (z >= ZMIN) & (z < ZMAX)
    ra, dec, z = ra[keep], dec[keep], z[keep]
    # plain mock and its randoms (more than NRAND: the others serve as unclustered mocks for the shot noise of mock 0)
    for kind, sel in (("plain", np.ones(len(z), dtype=bool)),
                      ("modulated", gen.random(len(z)) < completeness[hp.ang2pix(MOD_NSIDE, ra, dec, lonlat=True)])):
        path = common.catalogue_path(cutout(i, kind)); path.parent.mkdir(parents=True, exist_ok=True)
        Table({'RA': ra[sel], 'DEC': dec[sel], 'Z': z[sel], 'NZ': np.full(sel.sum(), NBAR), 'ID': np.arange(sel.sum())}).write(path, format='fits', overwrite=True)
    nreal = NRAND + (NSHOT if i == 0 else 0)
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_random.py"), "--cutout", cutout(i), "--nreal", str(nreal), "--seed", str(177 + i),
                    "--ra-range", str(RA[0]), str(RA[1]), "--dec-range", str(DEC[0]), str(DEC[1])], check=True, stdout=subprocess.DEVNULL)
    # the modulated mock uses the same randoms: the analysis does not know the modulation
    for j in range(nreal):
        link = common.random_path(cutout(i, "modulated"), j)
        if not link.exists():
            os.symlink(common.random_path(cutout(i), j), link)


if mode == "mocks":
    n_mock, n_mc = int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40
    estimators = {}
    for i in range(n_mock):
        out = os.path.join(work, "num%03d.npz" % i)
        if os.path.exists(out) and i > 0:
            continue
        t = time.time()
        make_mock(i)
        results = {}
        for kind in ("plain", "modulated"):
            data, rand = mp.load_bin(cutout(i, kind), ZMIN, ZMAX, NRAND, P0)
            geo = os.path.join(work, "geometry.npz")          # the same mesh for every mock
            if not os.path.exists(geo):
                boxsize, boxcenter, gridsize = mp.box_geometry(data, rand, PAD, K_EDGES[-1] + MARGIN + 2*DK_TH)
                np.savez(geo, boxsize=boxsize, boxcenter=boxcenter, gridsize=gridsize)
            g = np.load(geo)
            fields = mp.paint_fields(data, rand, g['boxsize'], g['gridsize'], g['boxcenter'], nthreads=NTHREADS)
            for aic in (False, True):
                if aic not in estimators:
                    # estimators of mock 0 (plain); the numerator does not use their masks, the angular pixels are the same for all mocks
                    estimators[aic] = mp.setup_estimator(fields, g['boxsize'], g['gridsize'], g['boxcenter'], K_EDGES, LMAX, mp.effective_redshift(rand),
                                                         r_edges=mp.radial_edges(ZMIN, ZMAX, DZ), nthreads=NTHREADS, aic_nside=AIC_NSIDE if aic else None)
                    base, pspec = estimators[aic]
                    k_th = mp.theory_edges(base, K_EDGES, DK_TH, MARGIN)
                    fishers, theories, _ = mp.monte_carlo(pspec, fields, os.path.join(work, "cache_aic%d" % aic), n_mc, 0, k_th, LMAX)
                    # shot noise: exact expression, and unclustered mocks (needed with the constraint), for the two sample sizes
                    rng = np.random.default_rng(5)
                    spare = [mp.mock_sample(cutout(0), j, ZMIN, ZMAX, P0, len(data['z']), rng) for j in range(NRAND, NRAND + NSHOT)]
                    thinned = []
                    for m in spare:
                        keep = rng.random(len(m['z'])) < 1.0 - 0.5*AMPLITUDE
                        thinned.append({key: value[keep] for key, value in m.items()})
                    np.savez(os.path.join(work, "matrices_aic%d.npz" % aic), fishers=fishers, theories=theories, k_th=k_th, sumw=fields['sum_wd'], sumw2=fields['sum_wd2'],
                             shot_exact=mp.shot_numerator(pspec, fields['mask_shot']),
                             shot_plain=mp.mock_numerators(pspec, fields, spare, g['boxsize'], g['gridsize'], g['boxcenter'], nthreads=NTHREADS),
                             shot_modulated=mp.mock_numerators(pspec, fields, thinned, g['boxsize'], g['gridsize'], g['boxcenter'], nthreads=NTHREADS))
                base, pspec = estimators[aic]
                density = mp.constrain_angular(pspec, fields['density'], fields['density_IC'], fields) if aic else fields['density']
                results["num_%s_aic%d" % (kind, aic)] = pspec.Pk_numerator(density)
            results.update({"sumw_" + kind: fields['sum_wd'], "sumw2_" + kind: fields['sum_wd2'], "ngal_" + kind: len(data['z'])})
        np.savez(out, **results)
        for kind in ("plain", "modulated"):                    # the catalogues are not needed again
            for f in common.cutout_dir(cutout(i, kind)).iterdir():
                if i > 0 or kind == "modulated":
                    f.unlink()
        print("mock %d: %d galaxies, %d after the modulation, %.0f s" % (i, results["ngal_plain"], results["ngal_modulated"], time.time() - t), flush=True)

else:
    nums = [np.load(os.path.join(work, f)) for f in sorted(os.listdir(work)) if f.startswith("num")]
    Nk, kc = len(K_EDGES) - 1, 0.5*(K_EDGES[1:] + K_EDGES[:-1])
    truth = lambda k: np.exp(-(k*SIGMA)**2)/NBAR
    np.set_printoptions(precision=3, linewidth=220, suppress=True)
    c = 1.0 - AMPLITUDE*np.linspace(0, 1, 100001)
    print("%d mocks, %.0f galaxies on average (%.0f after the modulation); <c^2>/<c>^2 - 1 = %.4f" % (
        len(nums), np.mean([n['ngal_plain'] for n in nums]), np.mean([n['ngal_modulated'] for n in nums]), np.mean(c**2)/np.mean(c)**2 - 1.0))
    print("k-bin centres:                      ", kc)
    for aic in (False, True):
        m = np.load(os.path.join(work, "matrices_aic%d.npz" % aic))
        Fs, Gs, k_th, n_mc = m['fishers'], m['theories'], m['k_th'], len(m['fishers'])
        F, G = Fs.mean(0), Gs.mean(0)
        p_fine = np.concatenate([truth(0.5*(k_th[1:] + k_th[:-1])), np.zeros(2*(len(k_th) - 1))])
        expected = np.linalg.solve(F, G @ p_fine)
        if aic:
            print("\nshot noise with the constraint / exact expression without it (l=0):", (m['shot_plain'].mean(0)/m['shot_exact'])[:Nk])
        for kind in ("plain", "modulated"):
            # shot noise: unclustered mocks with the constraint, the exact expression without; both rescaled to the sample
            shot0 = m['shot_' + kind].mean(0) if aic else m['shot_exact']
            rhs = np.array([(n['num_%s_aic%d' % (kind, aic)] - shot0*n['sumw2_' + kind]/m['sumw2'])/(n['sumw_' + kind]/m['sumw'])**2 for n in nums])
            est = np.linalg.solve(F, rhs.T).T
            mean, err = est.mean(0), est.std(0, ddof=1)/np.sqrt(len(nums))
            jk = []
            for j in range(n_mc):                               # Monte Carlo noise of the matrices
                keep = np.arange(n_mc) != j
                Fj, Gj = Fs[keep].mean(0), Gs[keep].mean(0)
                jk.append(np.linalg.solve(Fj, rhs.mean(0) - Gj @ p_fine))
            err = np.sqrt(err**2 + (n_mc - 1)/n_mc*np.sum((np.array(jk) - np.mean(jk, axis=0))**2, axis=0))
            print("\n=== %s mocks, %s the angular constraint ===" % (kind, "WITH" if aic else "without"))
            print("l=0: <P_hat>/expected               ", (mean/expected)[:Nk])
            for l in range(3):
                sl = slice(l*Nk, (l+1)*Nk); dev = ((mean - expected)/err)[sl]
                print("l=%d: (<P_hat>-expected)/error        %s   chi2 = %.1f for %d bins, %.1f without the last two" % (2*l, dev, np.sum(dev**2), Nk, np.sum(dev[:-2]**2)))
