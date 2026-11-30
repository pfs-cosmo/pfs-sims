"""Checks of scripts/theta_cut.py against the FFT-based estimator of PolyBin3D.

  python tests/validate_theta_cut.py pairs      # single pairs: pair formula against the FFT numerator
  python tests/validate_theta_cut.py matrices [NRAND NMC HALFWIDTH NGRID]   # all pairs of a toy survey: pair sums against PolyBin3D's F and G
  python tests/validate_theta_cut.py cut        # close pairs of a toy catalogue: numerator correction against the FFT
  python tests/validate_theta_cut.py mocks WORKDIR NMOCK [NMC]   # end to end, on mocks with a known power spectrum at all k
  python tests/validate_theta_cut.py report WORKDIR

pairs.    For pairs of unit-weight particles, the cross term of the FFT numerator,
          q(a + b) - q(a) - q(b), is compared with (-1)^(l/2) L_l(mu) I_lb(r). The FFT sums over
          the modes of a periodic box, so it also contains the periodic images of the pair; they
          are added to the formula here (in a survey the padding of the box makes them negligible).
matrices. If no angular cut is applied, the pair sums of theta_cut.matrix_corrections must
          reproduce the Fisher and theory matrices of PolyBin3D (Monte Carlo estimates on a mesh).
          This fixes the normalisation and the signs of all (l, l') blocks. A narrow survey
          (HALFWIDTH = 1 deg instead of the default 3.5) is elongated along the line of sight,
          like the close pairs, and makes the blocks with l != l' large enough to test; it needs
          a finer mesh (NGRID = 192) for PolyBin3D to resolve it.
cut.      For a small catalogue, the sum of the FFT cross terms of all pairs closer than
          theta_cut is compared with theta_cut.numerator_correction.
mocks.    Each mock is a Poisson process of pairs: parents are uniform, each has two members
          displaced from it by a Gaussian of dispersion SIGMA per axis. Its power spectrum is
          known at all k, P(k) = 1/n + exp(-k^2 SIGMA^2)/n, and most of the clustering is in
          close pairs, as for a one-halo term. The mocks go through scripts/measure_pk.py's
          functions for a 10 x 10 deg patch; with and without the theta-cut the mean bandpowers
          must equal window @ P.
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "PolyBin3D-PFS"))
import PolyBin3D as pb          # noqa: E402
import theta_cut as tc          # noqa: E402
from mesh import paint          # noqa: E402

NTHREADS = int(os.environ.get("OMP_NUM_THREADS", 16))
mode = sys.argv[1]
if mode in ("mocks", "report"):
    work = os.path.abspath(sys.argv[2])
    os.makedirs(work, exist_ok=True)
    os.environ["FS2_PFS_DIR"] = os.path.join(work, "FS2_PFS")     # before scripts/common.py is imported
rng = np.random.default_rng(7)
k_fid = np.logspace(-4, 1, 200)
P_fid = (k_fid, 1.0e4*np.ones_like(k_fid))


def estimator(boxsize, gridsize, boxcenter, k_edges, lmax=4, **kwargs):
    base = pb.PolyBin3D(boxsize, gridsize, Pk=P_fid, boxcenter=boxcenter, pixel_window='none', backend='fftw',
                        nthreads=NTHREADS, sightline='local')
    return base, pb.PSpec(base, k_edges, lmax=lmax, odd_l=False, **kwargs)


def pair_formula(pos_a, pos_b, k_edges, lmax=4, boxsize=None):
    """(-1)^(l/2) L_l(mu) I_lb(r) for one pair, mu from the direction to its midpoint; with boxsize,
    the 26 nearest periodic images of the pair are added."""
    mid = pos_a + pos_b
    shifts = [np.zeros(3)] if boxsize is None else [boxsize*np.array(n) for n in np.ndindex(3, 3, 3)] - boxsize
    out = 0.0
    for shift in shifts:
        sep = pos_a - pos_b + shift
        r = np.linalg.norm(sep)
        mu2 = (sep @ mid)**2/(r**2*(mid @ mid))
        out = out + tc.numerator_correction(np.array([[mu2**n for n in range(tc.NMOMENTS)]]), np.array([r]), k_edges, lmax)
    return out


if mode == "pairs":
    boxsize, gridsize, boxcenter = np.array([1600.0]*3), np.array([256]*3), np.array([0.0, 0.0, 2500.0])
    k_edges = np.arange(0.03, 0.37, 0.03)
    base, pspec = estimator(boxsize, gridsize, boxcenter, k_edges)
    Nk = pspec.Nk
    field = lambda pos: paint(pos[None, :], np.ones(1), boxsize, gridsize, boxcenter, nthreads=NTHREADS)
    # size of the monopole term of a pair at zero separation, to express differences in
    scale = np.tile((k_edges[1:]**3 - k_edges[:-1]**3)/(6.0*np.pi**2), 3)
    print("Nyquist frequency %.2f, fundamental %.4f h/Mpc" % (np.min(base.kNy), np.max(base.kF)))
    print("All numbers in units of the monopole term of a pair at zero separation, largest over the k-bins.")
    print("%8s %7s | %-26s | %-26s | %s" % ("r", "mu", "formula, l = 0, 2, 4", "FFT - formula", "FFT - formula with images"))
    worst = np.zeros(3)
    for r_par, r_perp in [(0.0, 3.0), (2.0, 2.0), (10.0, 1.0), (40.0, 2.5), (150.0, 2.0), (400.0, 1.0), (30.0, 30.0), (0.0, 60.0), (80.0, 40.0)]:
        a = boxcenter + rng.uniform(-60, 60, 3)
        los = a/np.linalg.norm(a)
        perp = np.cross(los, rng.standard_normal(3)); perp /= np.linalg.norm(perp)
        b = a + r_par*los + r_perp*perp
        fa, fb = field(a), field(b)
        fft = pspec.Pk_numerator(fa + fb) - pspec.Pk_numerator(fa) - pspec.Pk_numerator(fb)
        formula, images = pair_formula(a, b, k_edges), pair_formula(a, b, k_edges, boxsize=boxsize)
        size = lambda x: [np.abs(x/scale)[i*Nk:(i+1)*Nk].max() for i in range(3)]
        worst = np.maximum(worst, size(fft - formula))
        print("%8.1f %7.3f | %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f" % (
            np.hypot(r_par, r_perp), r_par/np.hypot(r_par, r_perp), *size(formula), *size(fft - formula), *size(fft - images)))
    print("largest |FFT - formula|: %.4f %.4f %.4f" % tuple(worst))

elif mode == "matrices":
    # toy survey: a square patch between 2350 and 2650 Mpc/h, with a density gradient
    n_rand = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
    n_mc = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    half = float(sys.argv[4]) if len(sys.argv) > 4 else 3.5
    ra, dec = np.radians(rng.uniform(-half, half, n_rand)), np.radians(rng.uniform(-half, half, n_rand))
    chi = rng.uniform(2350.0**3, 2650.0**3, n_rand)**(1.0/3.0)
    pos = chi[:, None]*np.column_stack((np.cos(dec)*np.sin(ra), np.sin(dec), np.cos(dec)*np.cos(ra)))
    weight = 1.0 + 0.5*(chi - 2500.0)/150.0
    boxsize, gridsize = np.array([760.0, 760.0, 760.0]), np.array([int(sys.argv[5]) if len(sys.argv) > 5 else 120]*3)
    boxcenter = np.array([0.0, 0.0, 2500.0])
    k_edges = np.arange(0.03, 0.26, 0.03)
    k_theory = np.arange(0.02, 0.2901, 0.005)
    halves = [slice(0, None, 2), slice(1, None, 2)]
    # masks normalised to a mean density of one particle per (10 Mpc/h)^3 inside the survey
    norm = 2.0*1.0e-3/(n_rand/(2.0*half*np.pi/180*2500.0)**2/300.0)
    masks = [norm*paint(pos[h], weight[h], boxsize, gridsize, boxcenter, nthreads=NTHREADS) for h in halves]
    base, pspec = estimator(boxsize, gridsize, boxcenter, k_edges, mask=0.5*(masks[0] + masks[1]))
    fishers, theories = [], []
    for i in range(n_mc):
        a, b = (0, 1) if i % 2 == 0 else (1, 0)
        fish, theory = pspec.compute_theory_contribution(1000 + i, k_theory, lmax_theory=4, maskA=masks[a], maskB=masks[b])
        fishers.append(fish); theories.append(theory)
    fishers, theories = np.array(fishers), np.array(theories)

    # the same from all pairs between the two halves: 1/2 Sum_{a in A, b in B} = integral over n_A(x) n_B(y) / 2
    r_edges = np.arange(0.0, 700.0, 0.25)
    moments, npairs = tc.pair_moments(pos[halves[0]], norm*weight[halves[0]], pos[halves[1]], norm*weight[halves[1]],
                                      theta_max=180.0, r_edges=r_edges, nthreads=NTHREADS)
    F, G = tc.matrix_corrections(0.5*moments, 0.5*(r_edges[1:] + r_edges[:-1]), k_edges, k_theory, 4)
    print("%d random points, %d pairs, %d Monte Carlo realizations on a %d^3 mesh" % (n_rand, npairs, n_mc, gridsize[0]))
    Nk, Nth = len(k_edges) - 1, len(k_theory) - 1
    print("Sum over each (l, l') block: pair sum, PolyBin3D +- Monte Carlo error, difference in units of the error")
    for name, pair, mc, ncol in (("Fisher matrix", F, fishers, Nk), ("Theory matrix", G, theories, Nth)):
        print(name)
        for il in range(3):
            for jl in range(3):
                block = (slice(il*Nk, (il+1)*Nk), slice(jl*ncol, (jl+1)*ncol))
                # for the Fisher matrix use the diagonal of the block, where the signal is
                each = np.array([np.trace(m[block]) if ncol == Nk else m[block].sum() for m in mc])
                value = np.trace(pair[block]) if ncol == Nk else pair[block].sum()
                err = each.std(ddof=1)/np.sqrt(n_mc)
                print("  (%d, %d): %11.4e   %11.4e +- %.1e   %+5.1f   ratio %.3f" % (2*il, 2*jl, value, each.mean(), err, (value - each.mean())/err, value/each.mean()))
    each = np.array([t[:Nk, :Nth].sum(1) for t in theories])
    print("Theory matrix, l = l' = 0, row sums, (pair sum - PolyBin3D)/error:", np.round((G[:Nk, :Nth].sum(1) - each.mean(0))/(each.std(0, ddof=1)/np.sqrt(n_mc)), 1))
    print("                                 pair sum / PolyBin3D:", np.round(G[:Nk, :Nth].sum(1)/each.mean(0), 3))

elif mode == "cut":
    theta_cut = 0.1
    n = 500
    ra, dec = np.radians(rng.uniform(-2.0, 2.0, n)), np.radians(rng.uniform(-2.0, 2.0, n))
    chi = rng.uniform(2350.0, 2650.0, n)
    pos = chi[:, None]*np.column_stack((np.cos(dec)*np.sin(ra), np.sin(dec), np.cos(dec)*np.cos(ra)))
    weight = rng.uniform(0.5, 1.5, n)*rng.choice([1.0, -0.4], n)       # signed, like galaxies and randoms
    boxsize, gridsize, boxcenter = np.array([640.0]*3), np.array([192]*3), np.array([0.0, 0.0, 2500.0])
    k_edges = np.arange(0.04, 0.45, 0.04)
    base, pspec = estimator(boxsize, gridsize, boxcenter, k_edges)
    Nk = pspec.Nk
    r_edges = np.arange(0.0, 400.0, 0.1)
    moments, npairs = tc.pair_moments(pos, weight, theta_max=theta_cut, r_edges=r_edges, nthreads=NTHREADS)
    correction = tc.numerator_correction(moments, 0.5*(r_edges[1:] + r_edges[:-1]), k_edges, 4)
    # the same pairs one by one with the FFT
    unit = pos/chi[:, None]
    close = np.argwhere(np.triu(unit @ unit.T > np.cos(np.radians(theta_cut)), k=1))
    field = lambda i: paint(pos[i][None, :], weight[i:i+1], boxsize, gridsize, boxcenter, nthreads=NTHREADS)
    single = {i: pspec.Pk_numerator(field(i)) for i in np.unique(close)}
    fft = sum(pspec.Pk_numerator(field(i) + field(j)) - single[i] - single[j] for i, j in close)
    print("%d particles, %d pairs closer than %.2f deg (pair counter: %d)" % (n, len(close), theta_cut, npairs))
    for il in range(3):
        sl = slice(il*Nk, (il+1)*Nk)
        print("l = %d: correction / FFT:" % (2*il), np.round(correction[sl]/fft[sl], 4))
    total = pspec.Pk_numerator(paint(pos, weight, boxsize, gridsize, boxcenter, nthreads=NTHREADS))
    print("size of the close-pair term relative to the full numerator (l = 0):", np.round(fft[:Nk]/total[:Nk], 4))


elif mode in ("mocks", "report"):
    import subprocess
    import time
    from astropy.table import Table
    import common
    import measure_pk as mp

    ZMIN, ZMAX, RA, DEC = 1.2, 1.5, (150.0, 160.0), (10.0, 20.0)
    NBAR, SIGMA, NRAND, P0, PAD, LMAX, DZ = 5.0e-4, 3.0, 10, 1.0e4, 1000.0, 4, 0.01
    K_EDGES = 0.03 + 0.02*np.arange(14)
    DK_TH, MARGIN, THETA, KMAX_TH, DR = 0.002, 0.05, 0.05, 1.5, 0.2
    cutout = lambda i: "pairmock%03d" % i
    mp.comoving_distance(1.0)

    def make_mock(i):
        gen = np.random.default_rng(5000 + i)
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
        path = common.catalogue_path(cutout(i)); path.parent.mkdir(parents=True, exist_ok=True)
        Table({'RA': ra[keep], 'DEC': dec[keep], 'Z': z[keep], 'NZ': np.full(keep.sum(), NBAR), 'ID': np.arange(keep.sum())}).write(path, format='fits', overwrite=True)
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_random.py"), "--cutout", cutout(i), "--nreal", str(NRAND), "--seed", str(77 + i),
                        "--ra-range", str(RA[0]), str(RA[1]), "--dec-range", str(DEC[0]), str(DEC[1])], check=True, stdout=subprocess.DEVNULL)

    if mode == "mocks":
        n_mock, n_mc = int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40
        for i in range(n_mock):
            out = os.path.join(work, "num%03d.npz" % i)
            if os.path.exists(out):
                continue
            t = time.time()
            make_mock(i)
            data, rand = mp.load_bin(cutout(i), ZMIN, ZMAX, NRAND, P0)
            geo = os.path.join(work, "geometry.npz")          # the same mesh for every mock, so that the matrices of mock 0 apply to all
            if not os.path.exists(geo):
                boxsize, boxcenter, gridsize = mp.box_geometry(data, rand, PAD, K_EDGES[-1] + MARGIN + 2*DK_TH)
                np.savez(geo, boxsize=boxsize, boxcenter=boxcenter, gridsize=gridsize)
            g = np.load(geo)
            fields = mp.paint_fields(data, rand, g['boxsize'], g['gridsize'], g['boxcenter'], nthreads=NTHREADS)
            base, pspec = mp.setup_estimator(fields, g['boxsize'], g['gridsize'], g['boxcenter'], K_EDGES, LMAX, mp.effective_redshift(rand),
                                             r_edges=mp.radial_edges(ZMIN, ZMAX, DZ), nthreads=NTHREADS)
            radius = np.linalg.norm(rand['pos'], axis=1)
            r_edges = DR*np.arange(int(np.ceil((radius.max() - radius.min() + 2*np.radians(THETA)*radius.max() + 1.0)/DR)) + 1 + 50)
            wd, wr = data['w']*data['w_fkp'], rand['w']*rand['w_fkp']
            moments_dd, moments_rr, npairs = tc.density_field_moments(data['pos'], wd, rand['pos'], wr, fields['alpha'], THETA, r_edges, nthreads=NTHREADS)
            if i == 0:
                k_th = mp.theory_edges(base, K_EDGES, DK_TH, MARGIN)
                fishers, theories, _ = mp.monte_carlo(pspec, fields, os.path.join(work, "cache"), n_mc, 0, k_th, LMAX)
                np.savez(os.path.join(work, "matrices.npz"), fishers=fishers, theories=theories, k_th=k_th, r_edges=r_edges)
            np.savez(out, num=pspec.Pk_numerator(fields['density']), shot=mp.shot_numerator(pspec, fields['mask_shot']), sumw=wd.sum(),
                     ngal=len(wd), moments_dd=moments_dd, moments_rr=moments_rr, npairs=npairs)
            # the catalogues are not needed again
            for f in common.cutout_dir(cutout(i)).iterdir():
                f.unlink()
            print("mock %d: %d galaxies, %d close galaxy pairs, %.0f s" % (i, len(wd), npairs[0], time.time() - t), flush=True)

    else:
        m = np.load(os.path.join(work, "matrices.npz"))
        nums = [np.load(os.path.join(work, f)) for f in sorted(os.listdir(work)) if f.startswith("num")]
        Nk, Nl, kc = len(K_EDGES) - 1, LMAX//2 + 1, 0.5*(K_EDGES[1:] + K_EDGES[:-1])
        F, G, k_th, n_mc = m['fishers'].mean(0), m['theories'].mean(0), m['k_th'], len(m['fishers'])
        k_ext = np.concatenate([k_th, k_th[-1] + DK_TH*np.arange(1, int((KMAX_TH - k_th[-1])/DK_TH) + 1)])
        r = 0.5*(m['r_edges'][1:] + m['r_edges'][:-1])
        sumw0 = nums[0]['sumw']
        # pair density of the survey: average over the mocks, rescaled to the number of galaxies of mock 0
        rr = np.mean([n['moments_rr']*(sumw0/n['sumw'])**2 for n in nums], axis=0)
        Fc, Gc = tc.matrix_corrections(rr, r, K_EDGES, k_ext, LMAX)
        nth, next_ = len(k_th) - 1, len(k_ext) - 1
        G_ext = np.zeros_like(Gc)
        for li in range(Nl):
            G_ext[:, li*next_:li*next_+nth] = G[:, li*nth:(li+1)*nth]
        truth = lambda k: np.exp(-(k*SIGMA)**2)/NBAR
        p_mesh = np.concatenate([truth(0.5*(k_th[1:] + k_th[:-1])), np.zeros(2*nth)])
        p_ext = np.concatenate([truth(0.5*(k_ext[1:] + k_ext[:-1])), np.zeros(2*next_)])
        expected = {"all pairs": np.linalg.solve(F, G @ p_mesh), "theta-cut": np.linalg.solve(F - Fc, (G_ext - Gc) @ p_ext)}
        est = {"all pairs": [], "theta-cut": []}
        for n in nums:
            scale = (n['sumw']/sumw0)**2                       # the mask scales with the number of galaxies
            close = tc.numerator_correction(n['moments_dd'], r, K_EDGES, LMAX)
            est["all pairs"].append(np.linalg.solve(F*scale, n['num'] - n['shot']))
            est["theta-cut"].append(np.linalg.solve((F - Fc)*scale, n['num'] - close - n['shot']))
        est = {key: np.array(value) for key, value in est.items()}
        np.set_printoptions(precision=3, linewidth=220, suppress=True)
        print("%d mocks, %.0f galaxies and %.0f close galaxy pairs on average, %d Monte Carlo realizations; theta-cut %.2f deg" % (
            len(nums), np.mean([n['ngal'] for n in nums]), np.mean([n['npairs'][0] for n in nums]), n_mc, THETA))
        print("k-bin centres:                      ", kc)
        print("P_true(k):                          ", truth(kc))
        # Monte Carlo noise of the mesh-based matrices (common to all mocks): jackknife over their realizations
        Fs, Gs = m['fishers'], m['theories']
        jk = {"all pairs": [], "theta-cut": []}
        for j in range(n_mc):
            keep = np.arange(n_mc) != j
            Fj, Gj = Fs[keep].mean(0), Gs[keep].mean(0)
            Gj_ext = np.zeros_like(Gc)
            for li in range(Nl):
                Gj_ext[:, li*next_:li*next_+nth] = Gj[:, li*nth:(li+1)*nth]
            rhs_all = np.mean([(n['num'] - n['shot'])/(n['sumw']/sumw0)**2 for n in nums], axis=0)
            rhs_cut = np.mean([(n['num'] - tc.numerator_correction(n['moments_dd'], r, K_EDGES, LMAX) - n['shot'])/(n['sumw']/sumw0)**2 for n in nums], axis=0)
            jk["all pairs"].append(np.linalg.solve(Fj, rhs_all - Gj @ p_mesh))
            jk["theta-cut"].append(np.linalg.solve(Fj - Fc, rhs_cut - (Gj_ext - Gc) @ p_ext))
        sig_mc = {key: np.sqrt((n_mc - 1)/n_mc*np.sum((np.array(v) - np.mean(v, axis=0))**2, axis=0)) for key, v in jk.items()}
        for key in est:
            mean, err = est[key].mean(0), est[key].std(0, ddof=1)/np.sqrt(len(nums))
            print("\n=== %s ===" % key)
            print("l=0: Monte Carlo error of the matrices / scatter error of the mean:", (sig_mc[key]/err)[:Nk])
            err = np.sqrt(err**2 + sig_mc[key]**2)
            print("l=0: expected bandpower             ", expected[key][:Nk])
            print("l=0: <P_hat>/expected               ", (mean/expected[key])[:Nk])
            for l in range(Nl):
                sl = slice(l*Nk, (l+1)*Nk); dev = ((mean - expected[key])/err)[sl]
                print("l=%d: (<P_hat>-expected)/error        %s   chi2 = %.1f for %d bins, %.1f without the last two" % (2*l, dev, np.sum(dev**2), Nk, np.sum(dev[:-2]**2)))
        diff = est["theta-cut"] - est["all pairs"]
        mean, err = diff.mean(0), diff.std(0, ddof=1)/np.sqrt(len(nums))
        pred = expected["theta-cut"] - expected["all pairs"]
        print("\n=== effect of the cut: theta-cut minus all pairs (the scatter of the mocks largely cancels) ===")
        for l in range(Nl):
            sl = slice(l*Nk, (l+1)*Nk)
            print("l=%d: predicted                       %s" % (2*l, pred[sl]))
            print("     measured                        %s" % mean[sl])
            print("     (measured-predicted)/error      %s   chi2 = %.1f for %d bins" % (((mean - pred)/err)[sl], np.sum((((mean - pred)/err)[sl])**2), Nk))

