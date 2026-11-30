"""End-to-end validation of scripts/measure_pk.py on lognormal mocks with a known power spectrum.

Each mock is a lognormal field in a periodic box, Poisson sampled in the survey footprint and one redshift bin
with a redshift-dependent density, in real space (so the true quadrupole and hexadecapole vanish). The randoms
are made by scripts/make_random.py, i.e. they take their redshifts from the mock itself, which imposes the
radial integral constraint. The measured bandpowers are compared with window @ P_true, with and without the
constraint in the normalization.

  python tests/validate_measure_pk.py mocks  WORKDIR FIRST LAST   # make mocks FIRST..LAST-1 and measure numerators
  python tests/validate_measure_pk.py fisher WORKDIR [N]          # N realizations of the Fisher and theory matrices of mock 0 (with and without RIC)
  python tests/validate_measure_pk.py report WORKDIR              # compare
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
ZBIN = 2; ZMIN, ZMAX = common.ZBINS[ZBIN]
NRAND, P0, PAD, LMAX, DZ = 20, 1.0e4, 1000.0, 4, 0.01
K_EDGES = 0.01 + 0.01*np.arange(15); DK_TH, MARGIN = 0.002, 0.03
BIAS, CELL, NGRID = 2.0, 8.0, 384                                        # mock: 3072 Mpc/h box
nbar = lambda z: 5.0e-4*(1.0 - 0.6*(z - ZMIN)/(ZMAX - ZMIN))             # declining density across the bin
cutout = lambda i: "mock%02d" % i

def survey_bounds():
    ra, dec, z = np.meshgrid(np.radians(np.linspace(*common.RA_RANGE, 60)), np.radians(np.linspace(*common.DEC_RANGE, 60)), [ZMIN, ZMAX], indexing='ij')
    chi = mp.comoving_distance(z)
    p = np.stack([chi*np.cos(dec)*np.cos(ra), chi*np.cos(dec)*np.sin(ra), chi*np.sin(dec)], -1).reshape(-1, 3)
    return p.min(0), p.max(0)

def mock_spectra():
    """Gaussian input spectrum on the mock grid and the resulting power of the piecewise-constant lognormal field."""
    kf, pf = mp.fiducial_pk(0.5*(ZMIN+ZMAX))
    k1 = 2*np.pi*np.fft.fftfreq(NGRID, d=CELL); k3 = 2*np.pi*np.fft.rfftfreq(NGRID, d=CELL)
    kk = np.sqrt(k1[:, None, None]**2 + k1[None, :, None]**2 + k3[None, None, :]**2)
    PG = BIAS**2*np.interp(kk, kf, pf); PG[0, 0, 0] = 0.
    V, N = (NGRID*CELL)**3, NGRID**3
    xiG = sfft.irfftn(PG, s=(NGRID,)*3, workers=NTHREADS)*N/V
    PLN = sfft.rfftn(np.expm1(xiG), workers=NTHREADS).real*V/N
    win = np.sinc(k1*CELL/2/np.pi)[:, None, None]**2*np.sinc(k1*CELL/2/np.pi)[None, :, None]**2*np.sinc(k3*CELL/2/np.pi)[None, None, :]**2
    edges = np.arange(0.002, 0.3, 0.004); ib = np.digitize(kk.ravel(), edges)
    cnt = np.bincount(ib, minlength=len(edges)+1)[1:-1]
    kmean = np.bincount(ib, weights=kk.ravel(), minlength=len(edges)+1)[1:-1]/cnt
    ptrue = np.bincount(ib, weights=(PLN*win).ravel(), minlength=len(edges)+1)[1:-1]/cnt
    return PG, xiG[0, 0, 0], kmean, ptrue

def make_mock(i, PG, sigma2):
    rng = np.random.default_rng(1000+i)
    N = NGRID**3; V = (NGRID*CELL)**3
    G = sfft.irfftn(sfft.rfftn(rng.standard_normal((NGRID,)*3), workers=NTHREADS)*np.sqrt(PG*N/V), s=(NGRID,)*3, workers=NTHREADS)
    lo, hi = survey_bounds(); origin = 0.5*(lo+hi) - 0.5*NGRID*CELL
    i0 = np.floor((lo-origin)/CELL).astype(int) - 1; i1 = np.ceil((hi-origin)/CELL).astype(int) + 1
    sub = np.exp(G[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] - 0.5*sigma2)       # 1 + delta in the cells near the survey
    nmax = nbar(ZMIN)
    counts = rng.poisson(nmax*CELL**3*sub)
    idx = np.repeat(np.indices(sub.shape).reshape(3, -1), counts.ravel(), axis=1).T
    pos = origin + (i0 + idx + rng.random(idx.shape))*CELL                    # uniform inside each cell
    chi = np.linalg.norm(pos, axis=1)
    z = np.interp(chi, mp._CHI_TABLE, mp._Z_TABLE)
    ra = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360.; dec = np.degrees(np.arcsin(pos[:, 2]/chi))
    keep = (ra > common.RA_RANGE[0]) & (ra < common.RA_RANGE[1]) & (dec > common.DEC_RANGE[0]) & (dec < common.DEC_RANGE[1]) & (z >= ZMIN) & (z < ZMAX)
    keep &= rng.random(len(z)) < nbar(z)/nmax
    path = common.catalogue_path(cutout(i)); path.parent.mkdir(parents=True, exist_ok=True)
    Table({'RA': ra[keep].astype(np.float32), 'DEC': dec[keep].astype(np.float32), 'Z': z[keep].astype(np.float32),
           'NZ': nbar(z[keep]).astype(np.float32), 'ID': np.arange(keep.sum())}).write(path, format='fits', overwrite=True)
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_random.py"), "--cutout", cutout(i), "--nreal", str(NRAND), "--seed", str(77+i)],
                   check=True, stdout=subprocess.DEVNULL)
    return int(keep.sum())

def estimator(i, ric):
    data, rand = mp.load_bin(cutout(i), ZMIN, ZMAX, NRAND, P0)
    boxsize, boxcenter, gridsize = mp.box_geometry(data, rand, PAD, K_EDGES[-1] + MARGIN + 2*DK_TH)
    # same mesh for every mock, so that the matrices of mock 0 apply to all of them
    geo = os.path.join(work, "geometry.npz")
    if os.path.exists(geo):
        g = np.load(geo); boxsize, boxcenter, gridsize = g['boxsize'], g['boxcenter'], g['gridsize']
    else:
        np.savez(geo, boxsize=boxsize, boxcenter=boxcenter, gridsize=gridsize)
    fields = mp.paint_fields(data, rand, boxsize, gridsize, boxcenter, nthreads=NTHREADS)
    r_edges = mp.radial_edges(ZMIN, ZMAX, DZ) if ric else None
    base, pspec = mp.setup_estimator(fields, boxsize, gridsize, boxcenter, K_EDGES, LMAX, mp.effective_redshift(rand), r_edges=r_edges, nthreads=NTHREADS)
    return fields, base, pspec, np.sum(data['w']*data['w_fkp'])

mp.comoving_distance(1.0)
if mode == "mocks":
    PG, sigma2, kmean, ptrue = mock_spectra()
    np.savez(os.path.join(work, "truth.npz"), k=kmean, p=ptrue)
    print("lognormal field: sigma_G^2 = %.2f on %.0f Mpc/h cells" % (sigma2, CELL), flush=True)
    for i in range(int(sys.argv[3]), int(sys.argv[4])):
        t = time.time(); ngal = make_mock(i, PG, sigma2)
        fields, base, pspec, sumw = estimator(i, ric=False)                  # numerator and shot noise do not depend on the RIC switch
        num = pspec.Pk_numerator(fields['density'])
        shot = mp.shot_numerator(pspec, fields['mask_shot'])
        shot_mc = np.array([pspec.compute_shot_contribution(int(1e6)+s) for s in range(5)]) if i == 0 else np.zeros((0, len(shot)))
        fkp = np.linalg.solve(fields['norm']*pspec.compute_fisher_ideal(Pk_fid=None), num); fkp[:pspec.Nk] -= fields['P_shot']
        np.savez(os.path.join(work, "num%02d.npz" % i), num=num, shot=shot, shot_mc=shot_mc, sumw=sumw, ngal=ngal, fkp=fkp)
        print("mock %d: %d galaxies, %.0f s" % (i, ngal, time.time()-t), flush=True)
elif mode == "fisher":
    n_mc = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    for ric in (True, False):
        fields, base, pspec, sumw = estimator(0, ric=ric)
        k_th = mp.theory_edges(base, K_EDGES, DK_TH, MARGIN)
        fishers, theories, _ = mp.monte_carlo(pspec, fields, os.path.join(work, "cache_ric%d" % ric), n_mc, 0, k_th, LMAX)
        np.savez(os.path.join(work, "matrices_ric%d.npz" % ric), fishers=fishers, theories=theories, k_th=k_th, sumw=sumw)
elif mode == "report":
    truth = np.load(os.path.join(work, "truth.npz"))
    nums = [np.load(os.path.join(work, f)) for f in sorted(os.listdir(work)) if f.startswith("num")]
    Nk = len(K_EDGES)-1; kc = 0.5*(K_EDGES[1:]+K_EDGES[:-1])
    np.set_printoptions(precision=3, linewidth=220, suppress=True)
    print("%d mocks, %.0f galaxies on average; k-bin centers:\n   %s" % (len(nums), np.mean([n['ngal'] for n in nums]), kc))
    solve = lambda F, m, rhs: np.linalg.solve(F*(rhs['sumw']/m['sumw'])**2, rhs['num']-rhs['shot'])   # the mask scales with the number of galaxies
    saved = {}
    for ric in (True, False):
        m = np.load(os.path.join(work, "matrices_ric%d.npz" % ric))
        Fs, Gs = m['fishers'], m['theories']; F, G = Fs.mean(0), Gs.mean(0); n_mc = len(Fs)
        kth = 0.5*(m['k_th'][1:]+m['k_th'][:-1])
        p_fine = np.concatenate([np.interp(kth, truth['k'], truth['p']), np.zeros(2*len(kth))])
        expected = np.linalg.solve(F, G@p_fine)
        est = np.array([solve(F, m, n) for n in nums])
        mean, sig1 = est.mean(0), est.std(0, ddof=1)
        # Monte Carlo noise of the matrices (common to all mocks): jackknife over their realizations
        jk = []
        for j in range(n_mc):
            keep = np.arange(n_mc) != j; Fj, Gj = Fs[keep].mean(0), Gs[keep].mean(0)
            jk.append(np.mean([solve(Fj, m, n) for n in nums], axis=0) - np.linalg.solve(Fj, Gj@p_fine))
        jk = np.array(jk); sig_mc = np.sqrt((n_mc-1)/n_mc*np.sum((jk-jk.mean(0))**2, axis=0))
        sig_mean = sig1/np.sqrt(len(nums)); tot = np.sqrt(sig_mean**2 + sig_mc**2)
        saved[ric] = (F, G, sig1, expected, p_fine)
        print("\n=== radial integral constraint %s in the normalization (%d Monte Carlo realizations) ===" % ("INCLUDED" if ric else "IGNORED", n_mc))
        print("l=0: <P_hat>/expected               ", (mean/expected)[:Nk])
        print("     error (mocks + MC) / expected  ", (tot/expected)[:Nk])
        for l in range(3):
            sl = slice(l*Nk, (l+1)*Nk); dev = ((mean-expected)/tot)[sl]
            # the last bins of a window-deconvolved estimate absorb power from beyond the measured range and are normally discarded
            print("l=%d: (<P_hat>-expected)/error        %s   chi2 = %.1f for %d bins, %.1f without the last two   [MC error / mock error: %.1f]"
                  % (2*l, dev, np.sum(dev**2), Nk, np.sum(dev[:-2]**2), np.median((sig_mc/sig_mean)[sl])))
    # effect of the constraint itself: both sets of matrices use the same random fields, so their difference is nearly free of MC noise
    F, G, sig1, expected, p_fine = saved[False]
    bias = np.linalg.solve(F, (saved[True][1]-G)@p_fine)
    print("\n=== predicted bias of the bandpowers if the constraint is ignored ===")
    print("l=0: bias / P_0                     ", (bias/expected)[:Nk])
    for l in range(3):
        print("l=%d: bias / error of ONE mock       " % (2*l), (bias/sig1)[l*Nk:(l+1)*Nk])
    fkp = np.array([n['fkp'] for n in nums])
    print("\nwindowed FKP monopole / P_true(k) (no window correction, for orientation):", (fkp.mean(0)[:Nk]/np.interp(kc, truth['k'], truth['p'])))
