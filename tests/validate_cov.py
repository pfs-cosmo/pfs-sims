"""Validation of the Gaussian covariance of scripts/measure_pk.py (--n-cov) on mocks in a thin strip.

Each mock is a Gaussian density field (not lognormal: the covariance to be tested has no non-Gaussian terms)
with a known power spectrum, Poisson sampled in a strip of 20 x 2.4 deg and one redshift bin with a density
that falls across the bin, in real space. The randoms are made by scripts/make_random.py, so they take their
redshifts from the mock, which imposes the radial integral constraint. The scatter of the bandpowers between
the mocks is compared with the covariance computed for the mask of mock 0.

  python tests/validate_cov.py mocks    WORKDIR FIRST LAST   # make mocks FIRST..LAST-1 and measure their numerators
  python tests/validate_cov.py matrices WORKDIR [N]          # N realizations of the Fisher/theory matrices and of the covariance, for mock 0
  python tests/validate_cov.py report   WORKDIR              # compare
"""
import os, subprocess, sys, time
import numpy as np
from scipy import fft as sfft
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mode, work = sys.argv[1], os.path.abspath(sys.argv[2])
os.makedirs(work, exist_ok=True)
os.environ["FS2_PFS_DIR"] = os.path.join(work, "FS2_PFS")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import common, measure_pk as mp
from astropy.table import Table

NTHREADS = int(os.environ.get("OMP_NUM_THREADS", 8))
ZBIN = 1; ZMIN, ZMAX = common.ZBINS[ZBIN]
RA_RANGE, DEC_RANGE = (145.0, 165.0), (0.0, 2.4)                         # the strip
NRAND, P0, PAD, LMAX, DZ = 20, 1.0e4, 1000.0, 4, 0.01
K_EDGES = 0.01 + 0.02*np.arange(8); DK_TH, MARGIN = 0.002, 0.03          # bins of the width used for the survey
CELL, NCELL = 8.0, (160, 224, 64)                                        # mock: periodic box, much larger than the strip in every direction
SIGMA_G, K_CUT = 0.3, 0.25                                               # rms of the field per cell, and cutoff of its spectrum [h/Mpc]
nbar = lambda z: 1.5e-3*(1.0 - 0.6*(z - ZMIN)/(ZMAX - ZMIN))             # declining density across the bin
cutout = lambda i: "mock%03d" % i

def survey_bounds():
    ra, dec, z = np.meshgrid(np.radians(np.linspace(*RA_RANGE, 60)), np.radians(np.linspace(*DEC_RANGE, 20)), [ZMIN, ZMAX], indexing='ij')
    chi = mp.comoving_distance(z)
    p = np.stack([chi*np.cos(dec)*np.cos(ra), chi*np.cos(dec)*np.sin(ra), chi*np.sin(dec)], -1).reshape(-1, 3)
    return p.min(0), p.max(0)

def geometry():
    """The same mesh for every mock, so that the matrices of mock 0 apply to all of them."""
    lo, hi = survey_bounds()
    boxsize = (hi - lo) + PAD + 2*CELL
    gridsize = np.asarray(np.ceil(1.01*(K_EDGES[-1] + MARGIN + 2*DK_TH)/(np.pi/boxsize)), dtype=int)
    return boxsize, 0.5*(hi + lo), gridsize + gridsize % 2

def mock_spectrum():
    """Power spectrum of the Gaussian field on the modes of the mock box, and the same as a function of k
    for the piecewise-constant field (angle-averaged window of the cells)."""
    kf, pf = mp.fiducial_pk(0.5*(ZMIN+ZMAX))
    ks = [2*np.pi*np.fft.fftfreq(n, d=CELL) for n in NCELL[:2]] + [2*np.pi*np.fft.rfftfreq(NCELL[2], d=CELL)]
    kk = np.sqrt(ks[0][:, None, None]**2 + ks[1][None, :, None]**2 + ks[2][None, None, :]**2)
    shape = lambda k: np.interp(k, kf, pf)*np.exp(-(k/K_CUT)**2)
    PG = shape(kk); PG[0, 0, 0] = 0.
    V = np.prod(NCELL)*CELL**3
    weight = np.where((np.arange(NCELL[2]//2 + 1) % (NCELL[2]//2)) == 0, 1.0, 2.0)[None, None, :]       # real FFT: half of the modes
    amplitude = SIGMA_G**2/(np.sum(PG*weight)/V)
    k = np.concatenate([[0.0], np.arange(1, 2401)*5.0e-4])
    unit = np.random.default_rng(5).standard_normal((4000, 3)); unit /= np.linalg.norm(unit, axis=1)[:, None]
    window = np.array([np.mean(np.prod(np.sinc(q*unit*CELL/2/np.pi)**2, axis=1)) for q in k])
    return amplitude*PG, k, amplitude*shape(k)*window

def make_mock(i, PG):
    rng = np.random.default_rng(3000+i)
    N = np.prod(NCELL); V = N*CELL**3
    G = sfft.irfftn(sfft.rfftn(rng.standard_normal(NCELL), workers=NTHREADS)*np.sqrt(PG*N/V), s=NCELL, workers=NTHREADS)
    lo, hi = survey_bounds(); origin = 0.5*(lo+hi) - 0.5*np.array(NCELL)*CELL
    i0 = np.floor((lo-origin)/CELL).astype(int) - 1; i1 = np.ceil((hi-origin)/CELL).astype(int) + 1
    assert np.all(i0 >= 0) and np.all(i1 <= np.array(NCELL)), "the strip does not fit in the mock box"
    sub = np.clip(1.0 + G[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]], 0.0, None)   # 1 + delta in the cells near the survey
    nmax = nbar(ZMIN)
    counts = rng.poisson(nmax*CELL**3*sub)
    idx = np.repeat(np.indices(sub.shape).reshape(3, -1), counts.ravel(), axis=1).T
    pos = origin + (i0 + idx + rng.random(idx.shape))*CELL                    # uniform inside each cell
    chi = np.linalg.norm(pos, axis=1)
    z = np.interp(chi, mp._CHI_TABLE, mp._Z_TABLE)
    ra = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360.; dec = np.degrees(np.arcsin(pos[:, 2]/chi))
    keep = (ra > RA_RANGE[0]) & (ra < RA_RANGE[1]) & (dec > DEC_RANGE[0]) & (dec < DEC_RANGE[1]) & (z >= ZMIN) & (z < ZMAX)
    keep &= rng.random(len(z)) < nbar(z)/nmax
    path = common.catalogue_path(cutout(i)); path.parent.mkdir(parents=True, exist_ok=True)
    Table({'RA': ra[keep].astype(np.float32), 'DEC': dec[keep].astype(np.float32), 'Z': z[keep].astype(np.float32),
           'NZ': nbar(z[keep]).astype(np.float32), 'ID': np.arange(keep.sum())}).write(path, format='fits', overwrite=True)
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_random.py"), "--cutout", cutout(i), "--nreal", str(NRAND), "--seed", str(77+i),
                    "--ra-range", *map(str, RA_RANGE), "--dec-range", *map(str, DEC_RANGE)], check=True, stdout=subprocess.DEVNULL)
    return int(keep.sum()), float(np.mean(G < -1.0))

def estimator(i):
    data, rand = mp.load_bin(cutout(i), ZMIN, ZMAX, NRAND, P0)
    boxsize, boxcenter, gridsize = geometry()
    fields = mp.paint_fields(data, rand, boxsize, gridsize, boxcenter, nthreads=NTHREADS)
    base, pspec = mp.setup_estimator(fields, boxsize, gridsize, boxcenter, K_EDGES, LMAX, mp.effective_redshift(rand),
                                     r_edges=mp.radial_edges(ZMIN, ZMAX, DZ), nthreads=NTHREADS)
    return fields, base, pspec, np.sum(data['w']*data['w_fkp'])

mp.comoving_distance(1.0)
if mode == "mocks":
    PG, k, ptrue = mock_spectrum()
    np.savez(os.path.join(work, "truth.npz"), k=k, p=ptrue)
    for i in range(int(sys.argv[3]), int(sys.argv[4])):
        t = time.time(); ngal, clipped = make_mock(i, PG)
        fields, base, pspec, sumw = estimator(i)
        num = pspec.Pk_numerator(fields['density'])
        shot = mp.shot_numerator(pspec, fields['mask_shot'])
        np.savez(os.path.join(work, "num%03d.npz" % i), num=num, shot=shot, sumw=sumw, ngal=ngal)
        if i > 0:                                                             # the matrices need the files of mock 0 only
            for f in os.listdir(common.cutout_dir(cutout(i))):
                os.remove(common.cutout_dir(cutout(i)) / f)
        print("mock %d: %d galaxies, %.1e of the cells clipped at zero density, %.0f s" % (i, ngal, clipped, time.time()-t), flush=True)
elif mode == "matrices":
    n_mc = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    truth = np.load(os.path.join(work, "truth.npz"))
    fields, base, pspec, sumw = estimator(0)
    k_th = mp.theory_edges(base, K_EDGES, DK_TH, MARGIN)
    fishers, theories, _ = mp.monte_carlo(pspec, fields, os.path.join(work, "cache"), n_mc, 0, k_th, LMAX)
    covs = mp.monte_carlo_covariance(pspec, os.path.join(work, "cache"), n_mc, [truth['k'], truth['p'], np.zeros(len(truth['k'])), np.zeros(len(truth['k']))])
    res = mp.assemble(np.zeros(pspec.N_bins), fishers, theories, np.zeros(pspec.N_bins), pspec, fields, covs=covs)
    np.savez(os.path.join(work, "matrices.npz"), fishers=fishers, theories=theories, covs=covs, k_th=k_th, sumw=sumw, cov=res['cov'], cov_fkp=res['cov_fkp'],
             fisher_ideal=res['fisher_ideal'], fisher_cond=res['fisher_cond'])
elif mode == "report":
    truth = np.load(os.path.join(work, "truth.npz"))
    m = np.load(os.path.join(work, "matrices.npz"))
    nums = [np.load(os.path.join(work, f)) for f in sorted(os.listdir(work)) if f.startswith("num")]
    Nk = len(K_EDGES)-1; kc = 0.5*(K_EDGES[1:]+K_EDGES[:-1]); n = len(nums)
    np.set_printoptions(precision=3, linewidth=220, suppress=True)
    F, G = m['fishers'].mean(0), m['theories'].mean(0)
    kth = 0.5*(m['k_th'][1:]+m['k_th'][:-1])
    p_fine = np.concatenate([np.interp(kth, truth['k'], truth['p']), np.zeros(2*len(kth))])
    print("%d mocks, %.0f galaxies on average; %d realizations of the matrices; condition number of the Fisher matrix %.0f"
          % (n, np.mean([x['ngal'] for x in nums]), len(m['covs']), m['fisher_cond']))
    print("k-bin centers:", kc)
    for name, norm, cov in (("unwindowed", F, m['cov']), ("windowed FKP", m['fisher_ideal'], m['cov_fkp'])):
        # the mask scales with the number of galaxies
        est = np.array([np.linalg.solve(norm*(x['sumw']/m['sumw'])**2, x['num']-x['shot']) for x in nums])
        expected = np.linalg.solve(norm, G@p_fine)
        mean, var = est.mean(0), est.var(0, ddof=1)
        sample = np.cov(est.T)
        print("\n--- %s bandpowers ---" % name)
        print("bias of the mean in units of its error (l = 0, 2, 4):")
        print((mean-expected).reshape(3, Nk)/np.sqrt(var.reshape(3, Nk)/n))
        ratio = var/np.diag(cov)
        print("variance between mocks / Gaussian covariance, per bin (expected scatter %.2f):" % np.sqrt(2.0/(n-1)))
        print(ratio.reshape(3, Nk))
        print("   mean per multipole:", ratio.reshape(3, Nk).mean(1), " all:", ratio.mean())
        # Monte Carlo error of the predicted variance from the scatter of its realizations
        inv = np.linalg.inv(norm)
        each = np.array([np.diag(inv@c@inv.T) for c in m['covs']])
        print("   Monte Carlo error of the predicted variances (relative, mean over bins): %.3f" % np.mean(each.std(0, ddof=1)/np.sqrt(len(each))/np.diag(cov)))
        d = est - mean
        chi2 = np.einsum('ia,ab,ib->i', d, np.linalg.inv(cov), d)
        dof = len(mean)*(n-1)/n
        print("chi^2 of the mocks about their mean with the full Gaussian covariance: %.2f per mock for %.1f expected -> ratio %.3f +- %.3f"
              % (chi2.mean(), dof, chi2.mean()/dof, chi2.std(ddof=1)/np.sqrt(n)/dof))
        s, c = np.sqrt(np.diag(sample)), np.sqrt(np.diag(cov))
        rs, rc = sample/np.outer(s, s), cov/np.outer(c, c)
        print("correlation of neighbouring k-bins of P0: mocks", np.diag(rs, 1)[:Nk-1], "\n                                    predicted", np.diag(rc, 1)[:Nk-1])
        print("correlation of P0 and P2 in the same bin: mocks", np.diag(rs, Nk)[:Nk], "\n                                    predicted", np.diag(rc, Nk)[:Nk])
