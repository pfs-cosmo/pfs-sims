"""Power spectrum multipoles of the fibre-assigned DR1 mock and their Gaussian covariance; correlation function multipoles.

  python dr1_forecast.py fiducial   # clustering signal for the covariance -> output/dr1/pk_fiducial_<zmin>-<zmax>.dat
  python dr1_forecast.py report     # after measure_pk.py has run on the two pieces of DR1 (jobs/dr1_local.sh)
  python dr1_forecast.py xi         # after calc_xi.py has run on the two pieces (jobs/dr1_xi_local.sh)

Fiducial signal. The Gaussian covariance needs the clustering signal at every wavenumber of the mesh
(measure_pk.py --pk-cov). It is taken from the mock itself: in each redshift bin the multipoles measured on the
three fields of the full survey mock (all ELGs, output/fs2_fdfc) are averaged and divided by the linear matter
power spectrum; a low-order polynomial in k is fitted to each ratio, which is kept constant outside the fitted
range, and multiplied by the linear spectrum again. This is an input of the covariance only.

Report. DR1 has two pieces (dr1.PIECES), which are independent: their bandpowers and Gaussian covariances are
combined by inverse-variance weighting. The signal-to-noise is that of the multipoles measured on the full
survey mock (all ELGs, 984 deg^2; same k-bins), which have much smaller errors than those of DR1.

The DR1 bandpowers are those of the estimator without the pairs closer than 0.05 deg (measure_pk.py --theta-cut),
which differ from the bandpowers of all pairs by a nearly constant offset of the monopole. The full survey mock is
therefore compared in the same form (its bandpowers "pk", measured with the same cut), while the fiducial signal
of the covariance is fitted to its bandpowers of all pairs ("pk_all_pairs").

Correlation function. The multipoles of the two pieces (calc_xi.py: kNN weights, same cut of close pairs, corrected
for the radial integral constraint) are combined with the number of pairs of each piece at each separation as
weight, and written to output/dr1/xi_ell_<zmin>-<zmax>_dr1.dat and .npz. There is no covariance for them yet.
All ELGs under the DR1 pointings, measured and combined in the same way, show what the sample should reproduce:
they share its volume, so the difference between the two is free of cosmic variance.
"""
import argparse

import numpy as np

import common
import dr1
import measure_pk as mp


FULL_SURVEY = "fs2_fdfc"
FULL_TAGS = ("_ra100-177_thetacut0.05", "_ra177-260_thetacut0.05", "_ra300-60_thetacut0.05")
SAMPLE_TAG = "_upweighted_thetacut0.05"     # of the DR1 measurements: galaxies with a fibre, weighted, without close pairs
ALL_TAG = "_fkpmatched_thetacut0.05"        # all ELGs under the DR1 pointings with the FKP weights of the sample (correlation function only)
FIT_RANGE = (0.03, 0.39)          # bandpowers used for the fit of the fiducial signal [h/Mpc]
FIT_DEGREE = (2, 2, 1)            # of the polynomial in k for P_l / P_lin, l = 0, 2, 4


def fiducial_path(zmin, zmax):
    return dr1.DR1_DIR / "pk_fiducial_{}-{}.dat".format(zmin, zmax)


def linear_pk(k, z):
    k_lin, p_lin = mp.fiducial_pk(z)
    return np.exp(np.interp(np.log(np.maximum(k, k_lin[0])), np.log(k_lin), np.log(p_lin)))


def full_survey(zmin, zmax, key="pk"):
    """Multipoles of all ELGs of the full survey mock in a redshift bin: mean of the three fields weighted by
    their number of galaxies. key: "pk" for the bandpowers without the pairs closer than the theta-cut (as measured
    on DR1), "pk_all_pairs" for those of all pairs. Returns k, P_l(k) with shape (3, k), the effective redshift."""
    files = [np.load(common.output_dir(FULL_SURVEY) / "pk_ell_{}-{}{}.npz".format(zmin, zmax, tag)) for tag in FULL_TAGS]
    weight = np.array([float(f["n_data"]) for f in files])
    pk = np.sum([w*f[key] for w, f in zip(weight, files)], axis=0)/weight.sum()
    return files[0]["k"], pk, float(np.sum([w*float(f["z_eff"]) for w, f in zip(weight, files)])/weight.sum())


def make_fiducial(args):
    dr1.DR1_DIR.mkdir(parents=True, exist_ok=True)
    k_out = np.concatenate([[0.0], np.arange(1, 4001)*5.0e-4])
    for zmin, zmax in common.ZBINS:
        k, pk, z = full_survey(zmin, zmax, "pk_all_pairs")
        use = (k > FIT_RANGE[0]) & (k < FIT_RANGE[1])
        ratio = pk/linear_pk(k, z)
        # errors of the ratio fall roughly as 1/k (number of modes)
        fit = [np.polyfit(k[use], ratio[l][use], FIT_DEGREE[l], w=k[use]) for l in range(3)]
        out = np.array([np.polyval(fit[l], np.clip(k_out, *FIT_RANGE)) for l in range(3)])*linear_pk(k_out, z)
        np.savetxt(fiducial_path(zmin, zmax), np.column_stack([k_out, *out]),
                   header="clustering signal for the Gaussian covariance of DR1, from the full survey mock at z_eff = {:.4f}\n"
                          "k [h/Mpc], P0, P2, P4 [(Mpc/h)^3]".format(z))
        print("{} <= z < {}: z_eff = {:.3f} -> {}".format(zmin, zmax, z, fiducial_path(zmin, zmax)))


# ---------------------------------------------------------------- report
def load_piece(piece, zmin, zmax):
    """Bandpowers, window matrix and Gaussian covariance of a piece of DR1 in a redshift bin, or None if not there."""
    path = common.output_dir(dr1.NAME) / "pk_ell_{}-{}{}{}.npz".format(zmin, zmax, dr1.piece_tag(piece), SAMPLE_TAG)
    if not path.exists():
        return None
    f = np.load(path)
    if "cov" not in f.files:
        return None
    return {"k": f["k"], "pk": f["pk"].ravel(), "cov": f["cov"], "window": f["window"], "k_theory": f["k_theory"],
            "z_eff": float(f["z_eff"]), "n_data": int(f["n_data"]), "fisher_cond": float(f["fisher_cond"]),
            "n_cov": len(f["all_cov_num"]), "n_fisher": len(f["all_fisher"])}


def combine(zmin, zmax, kmin=0.03, kmax=0.39):
    """DR1 in a redshift bin: the two independent pieces combined by inverse-variance weighting, on the bandpowers
    with kmin < k < kmax. Returns None if a measurement with a covariance is missing, otherwise a dict:
    k; measured (this mock), sigma, reference (full survey mock): arrays (multipole, k); cov, corr of the
    concatenated multipoles; index of the bandpowers in use among all; pieces: the output of load_piece of each;
    chi2, dof: of the difference between measured and reference with cov."""
    pieces = {name: load_piece(name, zmin, zmax) for name in dr1.PIECES}
    if any(p is None for p in pieces.values()):
        return None
    k_all = next(iter(pieces.values()))["k"]
    use_k = (k_all > kmin) & (k_all < kmax)
    idx = np.flatnonzero(np.tile(use_k, 3))
    inv = {name: np.linalg.inv(p["cov"][np.ix_(idx, idx)]) for name, p in pieces.items()}
    cov = np.linalg.inv(sum(inv.values()))
    measured = cov @ sum(inv[name] @ p["pk"][idx] for name, p in pieces.items())
    sigma = np.sqrt(np.diag(cov))
    n_use = int(use_k.sum())
    k_full, pk_full, _ = full_survey(zmin, zmax)
    if not np.allclose(k_full, k_all):
        raise ValueError("the k-bins of DR1 and of the full survey mock differ")
    weight = np.array([p["n_data"] for p in pieces.values()], dtype=np.float64)
    # consistency of this mock with the full survey mock, which has a much smaller error (and contains the DR1 volume)
    difference = measured - pk_full[:, use_k].ravel()
    return {"chi2": float(difference @ np.linalg.solve(cov, difference)), "dof": len(difference),
            "k": k_all[use_k], "k_all": k_all, "index": idx, "pieces": pieces, "cov": cov, "corr": cov/np.outer(sigma, sigma),
            "measured": measured.reshape(3, n_use), "sigma": sigma.reshape(3, n_use), "reference": pk_full[:, use_k],
            "z_eff": float(np.sum(weight*[p["z_eff"] for p in pieces.values()])/weight.sum()), "n_data": int(weight.sum())}


def signal_to_noise(result, ells=(0, 2, 4), kmax=None):
    """Signal-to-noise of the given multipoles up to kmax with the full covariance of DR1; the signal is that of the full survey mock."""
    n_use = len(result["k"])
    select = np.concatenate([(np.full(n_use, 2*l in ells)) & ((result["k"] < kmax) if kmax is not None else True) for l in range(3)])
    signal = result["reference"].ravel()[select]
    return np.sqrt(signal @ np.linalg.solve(result["cov"][np.ix_(select, select)], signal))


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = []
    for izbin in args.zbins:
        zmin, zmax = common.ZBINS[izbin]
        result = combine(zmin, zmax, args.kmin, args.kmax)
        if result is None:
            print("{} <= z < {}: measurements of both pieces with a covariance are needed; skipped".format(zmin, zmax))
            continue
        k, n_use, measured, sigma, reference, corr = result["k"], len(result["k"]), result["measured"], result["sigma"], result["reference"], result["corr"]
        snr = {l: signal_to_noise(result, ells=(l,)) for l in (0, 2, 4)}
        snr.update({"all": signal_to_noise(result), "k<0.2": signal_to_noise(result, kmax=0.2)})

        print("\n=== {} <= z < {} ({:.2f} < k < {:.2f} h/Mpc) ===".format(zmin, zmax, args.kmin, args.kmax))
        print("galaxies with a fibre: " + ", ".join("{} {}".format(name, p["n_data"]) for name, p in result["pieces"].items()) + "; z_eff = {:.3f}".format(result["z_eff"]))
        print("condition number of the Fisher matrix: " + ", ".join("{} {:.0f}".format(name, p["fisher_cond"]) for name, p in result["pieces"].items()))
        print("DR1: measured on this mock, Gaussian error, and the full survey mock for comparison:")
        print("   k [h/Mpc]      P0   sigma  (full)  sigma/P0 |      P2   sigma  (full) |      P4   sigma  (full) | corr(k, next k) of P0")
        for i in range(n_use):
            print("   {:.2f}     {:8.0f} {:7.0f} {:7.0f}   {:6.3f}  | {:7.0f} {:7.0f} {:7.0f} | {:7.0f} {:7.0f} {:7.0f} |  {}".format(
                k[i], measured[0, i], sigma[0, i], reference[0, i], sigma[0, i]/reference[0, i], measured[1, i], sigma[1, i], reference[1, i],
                measured[2, i], sigma[2, i], reference[2, i], "{:+.2f}".format(corr[i, i + 1]) if i + 1 < n_use else ""))
        print("signal-to-noise: P0 {:.1f}, P2 {:.1f}, P4 {:.1f}, all {:.1f}; all with k < 0.2: {:.1f}".format(snr[0], snr[2], snr[4], snr["all"], snr["k<0.2"]))
        print("DR1 mock against the full survey mock: chi2 = {:.1f} for {} bandpowers".format(result["chi2"], result["dof"]))
        summary.append((zmin, zmax, result["z_eff"], result["n_data"], snr, result["chi2"], result["dof"]))

        np.savez(dr1.DR1_DIR / "forecast_{}-{}.npz".format(zmin, zmax), k=k, ells=np.array([0, 2, 4]), measured=measured, sigma=sigma, cov=result["cov"],
                 reference=reference, z_eff=result["z_eff"], n_data=result["n_data"], chi2=result["chi2"], **{"snr_" + str(key).replace("<", "_lt_"): value for key, value in snr.items()})

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        for l, colour in zip(range(3), ("C0", "C1", "C2")):
            axes[0].plot(k, k*reference[l], c=colour, lw=0.8, alpha=0.7)
            axes[0].errorbar(k + 0.002*(l - 1), k*measured[l], yerr=k*sigma[l], fmt=".", c=colour, ms=5, lw=1.0, label=r"$\ell = {}$".format(2*l))
            axes[1].plot(k, sigma[l]/reference[0], c=colour, label=r"$\sigma(P_{})/P_0$".format(2*l))
        axes[0].axhline(0.0, c="0.7", lw=0.8)
        axes[0].set(xlabel=r"$k\ [h\,\mathrm{Mpc}^{-1}]$", ylabel=r"$k P_\ell(k)\ [(h^{-1}\mathrm{Mpc})^2]$",
                    title="DR1 mock, {} < z < {} (thin lines: full survey mock, same cut)".format(zmin, zmax))
        axes[0].legend()
        axes[1].set(xlabel=r"$k\ [h\,\mathrm{Mpc}^{-1}]$", ylabel="relative error", yscale="log", title="Gaussian error of DR1")
        axes[1].legend()
        image = axes[2].imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
        axes[2].set(title=r"correlation matrix ($\ell$ = 0, 2, 4 blocks)")
        fig.colorbar(image, ax=axes[2])
        fig.tight_layout()
        fig.savefig(dr1.DR1_DIR / "forecast_{}-{}.png".format(zmin, zmax), dpi=130)
        plt.close(fig)

    if summary:
        print("\n=== summary: DR1, galaxies with a fibre, {:.2f} < k < {:.2f} h/Mpc ===".format(args.kmin, args.kmax))
        print("  z bin      z_eff  galaxies   S/N P0   S/N P2   S/N P4   S/N all  (k<0.2)   chi2 / bandpowers")
        for zmin, zmax, z_eff, n_data, snr, chi2, dof in summary:
            print("  {:.1f}-{:.1f}   {:.3f}  {:8d}   {:6.1f}   {:6.1f}   {:6.1f}   {:6.1f}   {:6.1f}   {:6.1f} / {}".format(
                zmin, zmax, z_eff, n_data, snr[0], snr[2], snr[4], snr["all"], snr["k<0.2"], chi2, dof))


# ---------------------------------------------------------------- correlation function
def xi_path(cutout, zmin, zmax, tag):
    return common.output_dir(cutout) / "xi_ell_{}-{}{}.npz".format(zmin, zmax, tag)


def full_survey_xi(zmin, zmax):
    """Correlation function multipoles of all ELGs of the full survey mock (same cut of close pairs, corrected for
    the radial integral constraint): mean of the three fields weighted by their number of galaxies, shape (3, s).
    Where it exists, the measurement with the FKP weights of the fibre samples is taken (tag fkpmatched)."""
    files = []
    for tag in FULL_TAGS:
        field, cut = tag.rsplit("_", 1)
        matched = xi_path(FULL_SURVEY, zmin, zmax, "{}_fkpmatched_{}".format(field, cut))
        files.append(np.load(matched if matched.exists() else xi_path(FULL_SURVEY, zmin, zmax, tag)))
    weight = np.array([float(f["n_data"]) for f in files])
    return files[0]["s_centre"], np.sum([w*f["xi"] for w, f in zip(weight, files)], axis=0)/weight.sum()


def combine_xi(zmin, zmax, sample=SAMPLE_TAG, weight=None):
    """Correlation function multipoles of DR1 in a redshift bin: the two pieces combined with their number of pairs
    at each separation as weight (the random-random pairs left by the cut, scaled to the galaxies: this is what
    adding the pair counts of the two pieces does to a monopole). sample: SAMPLE_TAG for the galaxies with a fibre,
    ALL_TAG for all ELGs under the pointings. weight: weights (s) of the pieces to use instead, e.g. those of
    another sample. Returns None if a piece is missing, otherwise a dict:
    s_centre, s (mean separation of the pairs); xi (corrected for the radial integral constraint), xi_ls (as
    measured), reference (full survey mock): arrays (multipole, s); window: the expectation of xi is
    window @ concatenate([xi_0(s_theory), xi_2(s_theory), xi_4(s_theory)]); pieces: xi, weight (s) and n_data of each."""
    paths = {name: xi_path(dr1.NAME, zmin, zmax, dr1.piece_tag(name) + sample) for name in dr1.PIECES}
    if not all(path.exists() for path in paths.values()):
        return None
    files = {name: np.load(path) for name, path in paths.items()}
    first = next(iter(files.values()))
    n_s = len(first["s_centre"])
    if weight is None:
        pairs = {name: float(f["n_data"])**2*(f["counts_rr"] - f["counts_close_rr"]).sum(axis=1) for name, f in files.items()}
        total = sum(pairs.values())
        weight = {name: p/total for name, p in pairs.items()}
    out = {key: sum(weight[name]*np.nan_to_num(f[key]) for name, f in files.items()) for key in ("xi", "xi_ls", "s")}
    out["window"] = sum(np.tile(weight[name], 3)[:, None]*f["window"] for name, f in files.items())
    s_full, reference = full_survey_xi(zmin, zmax)
    if not np.allclose(s_full, first["s_centre"]):
        raise ValueError("the bins of DR1 and of the full survey mock differ")
    n_data = np.array([int(f["n_data"]) for f in files.values()], dtype=np.float64)
    out.update(s_centre=first["s_centre"], s_theory=first["s_theory"], reference=reference, n_data=int(n_data.sum()),
               z_eff=float(np.sum(n_data*[float(f["z_eff"]) for f in files.values()])/n_data.sum()),
               pieces={name: {"xi": f["xi"], "xi_ls": f["xi_ls"], "weight": weight[name], "n_data": int(f["n_data"])} for name, f in files.items()})
    assert out["xi"].shape == (3, n_s)
    return out


def report_xi(args):
    for izbin in args.zbins:
        zmin, zmax = common.ZBINS[izbin]
        result = combine_xi(zmin, zmax)
        if result is None:
            print("{} <= z < {}: measurements of both pieces are needed; skipped".format(zmin, zmax))
            continue
        name = dr1.DR1_DIR / "xi_ell_{}-{}_dr1".format(zmin, zmax)
        everything = combine_xi(zmin, zmax, ALL_TAG, weight={piece: value["weight"] for piece, value in result["pieces"].items()})
        np.savez(str(name) + ".npz", zmin=zmin, zmax=zmax, **{key: value for key, value in result.items() if key != "pieces"},
                 **({} if everything is None else {"xi_all_elgs": everything["xi"]}),
                 **{"{}_{}".format(key, piece): value[key] for piece, value in result["pieces"].items() for key in ("xi", "weight", "n_data")})
        np.savetxt(str(name) + ".dat", np.column_stack([result["s"], *result["xi"], *result["xi_ls"]]),
                   header="DR1 mock, galaxies with a fibre (kNN weights, no pairs closer than 0.05 deg), {} <= z < {}, z_eff = {:.4f}\n"
                          "s [Mpc/h], xi0, xi2, xi4 (corrected for the radial integral constraint), xi0, xi2, xi4 (Landy-Szalay as measured)"
                          .format(zmin, zmax, result["z_eff"]))
        s, xi, reference = result["s_centre"], result["xi"], result["reference"]
        target = np.full_like(xi, np.nan) if everything is None else everything["xi"]
        print("\n=== {} <= z < {}: galaxies with a fibre: ".format(zmin, zmax)
              + ", ".join("{} {}".format(piece, value["n_data"]) for piece, value in result["pieces"].items()) + "; z_eff = {:.3f} ===".format(result["z_eff"]))
        print("s^2 xi_l [(Mpc/h)^2]: galaxies with a fibre (kNN weights), all ELGs under the DR1 pointings, all ELGs of the full survey mock")
        print("  s [Mpc/h]   xi0: kNN     all    full |  xi2: kNN     all    full |  xi4: kNN     all    full | weight of spring")
        for i in range(len(s)):
            print("  {:8.0f}   {:8.2f} {:7.2f} {:7.2f} |  {:8.2f} {:7.2f} {:7.2f} |  {:8.2f} {:7.2f} {:7.2f} |  {:6.3f}".format(
                s[i], *(s[i]**2*v[l, i] for l in range(3) for v in (xi, target, reference)), result["pieces"]["spring"]["weight"][i]))
        print("-> {}.dat and .npz".format(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fiducial", help="write the clustering signal for the covariance of each redshift bin")
    rep = sub.add_parser("report", help="signal, errors and signal-to-noise of DR1 from the measurements of its two pieces")
    rep.add_argument("--zbins", nargs="+", type=int, default=list(range(len(common.ZBINS))), help="indices of the redshift bins (default: all)")
    rep.add_argument("--kmin", type=float, default=0.03, help="use the bandpowers with centres above this [h/Mpc] (default: %(default)s)")
    rep.add_argument("--kmax", type=float, default=0.39, help="... and below this (default: %(default)s)")
    xi = sub.add_parser("xi", help="correlation function multipoles of DR1 from the measurements of its two pieces")
    xi.add_argument("--zbins", nargs="+", type=int, default=list(range(len(common.ZBINS))), help="indices of the redshift bins (default: all)")
    args = parser.parse_args()
    {"fiducial": make_fiducial, "report": report, "xi": report_xi}[args.command](args)


if __name__ == "__main__":
    main()
