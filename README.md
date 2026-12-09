# pfs-sims
At the moment it contains the scripts to build mock [OII] emission-line galaxy (ELG) catalogues
from the Euclid Flagship 2 (FS2) simulation and to measure their clustering.

## Installation
```bash
git clone https://github.com/pfs-cosmo/pfs-sims.git

cd pfs-sims

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Layout
| Path | Content |
| --- | --- |
| `scripts/common.py` | shared configuration (paths, cosmology, footprint, redshift bins) and helpers |
| `scripts/` | pipeline scripts, see below |
| `notebooks/` | exploration of the FS2 catalogue, HOD, clustering measurements and plots |
| `jobs/` | batch job scripts |
| `data/` | input tables: PFS sensitivity (`sensitivity/`), number densities, survey footprint (`fdfc_hp_window.fits`), flux-standard density |
| `output/<cutout>/` | measurements (`xi_ell_*.dat`, `pk_ell_*.dat`); not tracked |
| `output/fa/<run>/` | fiber-assignment runs: inputs, netflow outputs, merged result; not tracked |
| `pfs_co_fa_mock/`, `Subaru-PFS/`, `netflow-env/` | fiber-assignment code, PFS instrument packages and their Python environment; not tracked |
| `catalogs/` | FS2 catalogues and the mock catalogues derived from them; not tracked |

The FS2 catalogues (`FS2_PFS_Targets.fits`, `FS2_DM_M200c1e11.fits`) are expected in `catalogs/`.
Set the environment variable `FS2_PFS_DIR` to use another location.
Mock catalogues are written to `catalogs/<cutout>/` and the corresponding measurements to `output/<cutout>/`.

## Workflow
Run the scripts from the repository root; each of them has `--help`.
```bash
# 1. [OII] flux limit as a function of redshift from the PFS ETC output -> data/sensitivity/sensitivity.dat
python scripts/flux_limit.py

# 2. select ELGs in the footprint -> catalogs/30x30deg2_cutout/FS2_PFS_ELG_catalogue.fits
python scripts/make_catalogue.py
python scripts/make_catalogue.py --no-rsd --cutout 30x30deg2_cutout_noRSD   # real-space version

# 3. random catalogues -> catalogs/30x30deg2_cutout/FS2_PFS_random_XX.fits
python scripts/make_random.py

# 4. correlation function multipoles in redshift bin 0-4 -> output/30x30deg2_cutout/xi_ell_*.dat and .npz
python scripts/calc_xi.py 0 --nthreads 8
qsub jobs/calc_xi.sh          # all bins on a PBS cluster

# 5. power spectrum multipoles in redshift bin 0-4 -> output/30x30deg2_cutout/pk_ell_*.dat and .npz
python scripts/measure_pk.py 0 --nthreads 8
qsub jobs/measure_pk.sh       # all bins on a PBS cluster
```
The power spectrum is measured with the window-deconvolved estimator of PolyBin3D, using the copy in `PolyBin3D-PFS/`
(`pip install -e ./PolyBin3D-PFS`). The radial integral constraint is included in the normalization, because the randoms
take their redshifts from the data (`--no-ric` switches it off). `make_random.py` draws these redshifts from the
galaxies of the whole catalogue, so with `--ra-range` the redshift shells are tied over the whole footprint and only
the mean density over the field itself: the normalization is then the mixture f x (shells tied within the field) +
(1 - f) x (global integral constraint), with f the share of the field in the catalogue (`ric_fraction` in the `.npz`
file; `--ric-fraction` sets it by hand, `--n-ric-global` the number of extra Monte Carlo realizations for the second
term). Where the redshift distribution starts or ends inside the redshift range (0.6 < z < 0.9: no ELGs below
z = 0.69), the redshift shells at that end hold few or no randoms, which makes the Monte Carlo realizations of the
normalization noisy; the shells at both ends are merged until each end shell holds `--ric-min-fraction` (0.5%) of
the randoms. The `.npz` file also holds the theory matrix `window`:
the expected bandpowers are `window @ concatenate([P_0(k_theory), P_2(k_theory), P_4(k_theory)])`, with the model
evaluated at the centers `k_theory` of the fine theory bins. The last one or two k-bins absorb power from beyond the
measured range and should not be used. `tests/validate_measure_pk.py` checks the measurement on lognormal mocks. `notebooks/measure_pk.ipynb` is the earlier nbodykit-based version of the measurement.

The correlation function is measured with pycorr (Landy-Szalay) in bins of 4 Mpc/h up to 200 Mpc/h and 100 bins of mu,
with the same FKP weights and randoms as the power spectrum; the random-random pairs are counted within each random
catalogue and summed. The radial integral constraint is modelled here as well (`scripts/xi_pairs.py`): from the randoms,
`calc_xi.py` computes the matrix that gives the change of the measured multipoles for any correlation function, for
redshift shells of `--dz-ric` as in `measure_pk.py`, and corrects the multipoles with it (`--no-ric` switches it off).
- The `.dat` file holds the corrected multipoles and the multipoles as measured; the `.npz` file also xi(s, mu), the
  normalized pair counts and the matrices.
- The corrected multipoles take the correlation function itself as the model within the measured range. What is left,
  from separations beyond it, is in `window`: the expectation of the corrected multipoles is
  `window @ concatenate([xi_0(s_theory), xi_2(s_theory), xi_4(s_theory)])`, with theory bins up to `--ric-smax`
  (1000 Mpc/h).
- The constraint is that of the catalogue as it is made: `make_random.py` draws the redshifts of the randoms from
  the galaxies of the whole catalogue, so with `--ra-range` the shells are tied over the whole footprint and not over
  the measured field, and the field is normalized to its own mean density (the usual integral constraint, which is
  part of the matrix).
- `tests/validate_xi_ric.py` checks the matrix on lognormal mocks with redshift-space distortions on the survey
  footprint, measured with randoms of the true selection function and with randoms that take the redshifts of the
  mock galaxies.

## Fiber assignment
The PFS fibre assignment (netflow) is run on the FS2 targets with the code of
[pfs_co_fa_mock](https://github.com/jingssrs/pfs_co_fa_mock), cloned into `pfs_co_fa_mock/`. Its `core/` directory
mirrors the observation code and is not edited here; `scripts/run_fa.py` drives it.
```bash
# 1. inputs -> output/fa/fs2_fdfc/: science targets, pointings, mock sky positions and flux standards, config.yaml
python scripts/make_fa_input.py

# 2. assignment, pointing by pointing (about 5 s each, 2.3 h in total) -> output/fa/fs2_fdfc/nf_output/v0/
netflow-env/bin/python scripts/run_fa.py              # --resume continues an interrupted run

# 3. one table of science targets -> output/fa/fs2_fdfc/fa_result_v0.fits (ASSIGNED, NCOVER, ...),
#    and the stacked maps of the chance to get a fibre across the focal plane -> fa_focal_plane_v0.npz
python scripts/merge_fa.py

# 4. ELG catalogue and randoms on the observed footprint, with the columns FA_ASSIGNED, FA_NCOVER, FA_COMP,
#    FA_WEIGHT (catalogue only), NZ_FA, NZ_FAW and Z_FAW (randoms only)
python scripts/make_catalogue.py --cutout fs2_fdfc --fa
python scripts/make_random.py --cutout fs2_fdfc --fa

# optional, before step 4: further realisations of the assignment (steps 2 and 3 with --seed 1, 2, ...) and the
# selection probabilities from them -> output/fa/fs2_fdfc/fa_probability.fits, fa_reach.npz.
# Step 4 then adds the columns FA_PROB, FA_IIP, FA_REACH, NZ_IIP and Z_IIP (randoms only)
netflow-env/bin/python scripts/run_fa.py --seed 1 --threads 4     # several seeds can run side by side
python scripts/merge_fa.py --seed 1
python scripts/fa_probability.py
```
- **Footprint.** The HSC full-depth full-colour window (`data/fdfc_hp_window.fits`, HEALPix), observed with the real
  pointings of the PFS cosmology survey (`pfs_co_fa_mock/mock/data_raw/ppcList.ecsv`). `--footprint` alone applies
  the map without the pointings.
- **Placement of FS2.** The PFS fields straddle the equator, which is an edge of the FS2 octant, so the FS2 galaxies
  are rotated on the sky to lie under the fields (`FIELDS` in `scripts/common.py`). `RA` and `DEC` of these catalogues
  are the rotated positions; redshifts are unchanged. The autumn field (RA 330-40) takes one rotation. The spring field
  (RA 128-226) is 97 deg long, and two directions inside an octant are at most 90 deg apart, so no rotation fits it
  into the octant: it takes two rotations of about equal size that join in its middle, at RA = 177. The galaxy
  distributions on the two sides of the join are unrelated. The three rotations use separate parts of the octant, so
  the pieces are independent volumes (`notebooks/show_footprint.ipynb`). All 1698 pointings of the list are run (984 deg^2). HectoMap has no pointings
  in the list and is not placed.
- **Targets.** All rows of `FS2_PFS_Targets.fits` in the footprint compete for fibres, not only the ELGs. Only
  pointings whose whole field of view has FS2 galaxies are run, so no pointing sees an edge of the simulation.
- **Completeness from the pointings (`FA_COMP`).** The chance of a position on the sky to get a fibre, as fixed by
  the pointings alone: one minus the product, over the pointings that cover it in their order of assignment, of the
  chance to stay without a fibre at its position in the focal plane of that pointing (gaps between the spectrograph
  sectors, the low rim, dead positions; separate stacked maps for the first, second and later pass). Catalogue and
  randoms carry it, so the randoms can follow the geometry of the observed sample.
- **kNN weights (`FA_WEIGHT`).** The chance to get a fibre also falls with the local density of targets
  (at a coverage of two pointings: 0.77 for a target without another one within 0.013 deg, 0.33 with seven or more),
  so the galaxies with a fibre under-represent dense regions. Each target without a fibre therefore hands its
  `FA_COMP` in equal parts to the four nearest targets with a fibre (any redshift, typically within 0.02 deg), which
  keep their own (`common.fa_weights`): a nearest-neighbour upweighting with k = 4 neighbours, called kNN weights
  here. The weighted galaxies with a fibre then follow all galaxies times `FA_COMP`.
  `notebooks/show_fa_weights.ipynb` goes through the construction step by step.
- **Inverse-probability weights (`FA_IIP`).** netflow adds a seeded random offset to the cost of every target, so
  runs with different seeds are different, equally valid assignments of the same survey. `FA_PROB` is the fraction
  of the realisations in which a target got a fibre, and `FA_IIP` = 1/`FA_PROB` is the weight of a galaxy with a
  fibre in the realisation taken as the observation (seed 0). These weights restore every galaxy that can get a
  fibre; the others (gaps, dead positions, the rim) are accounted for by `FA_REACH` of catalogue and randoms, the
  chance that a position can be reached at all (`common.reachability`: from the focal-plane positions in the
  covering pointings, calibrated on the fraction of targets that got a fibre in at least one realisation).
  `NZ_IIP` and `Z_IIP` are the density and the random redshifts built with these weights.
- **Redshift distribution without the unobserved galaxies (`NZ_FAW`, `Z_FAW`).** `Z` and `NZ` of the randoms are
  resampled from all ELGs, which a survey does not have. `NZ_FAW` is the number density of all ELGs estimated from
  the galaxies with a fibre alone (their redshift histogram with the kNN weights, divided by the mean `FA_COMP`
  of the targets; it agrees with `NZ` to 0.5% in every redshift bin), and `Z_FAW` of the randoms is the redshift
  of a galaxy with a fibre drawn in proportion to its weight.
- **Calibration fibres.** As in the real runs, each pointing needs 400 sky fibres (20 in each of 20 regions of the
  focal plane) and up to 100 flux standards. Sky positions are uniform random points; flux standards are uniform
  random points with the surface density of the real ones as a function of RA (`data/fluxstd_density.dat`).
  There are no ancillary targets, which take about 100 fibres per pointing in the real survey.
- **Environment.** Step 2 needs the PFS packages and Gurobi with a licence in `~/gurobi.lic`. The versions are those
  of `pfs_co_fa/src_py/readme_setup.md`: Python 3.12, `ets_fiber_assigner` v3.7, `pfs_utils` and `datamodel`
  w.2026.24, `ics_cobraOps` v2.0.6, `ics_cobraCharmer` 1.5.5, `pfs_instdata` 1.8.79, cloned into `Subaru-PFS/` and
  installed without dependencies into the conda environment `netflow-env/`, plus `gurobipy`, `astroplan`, `sep`
  and `sqlalchemy`.

### Power spectrum of the fibre-assigned sample
```bash
# galaxies with a fibre in the autumn field, redshift bin 2, without pairs closer than 0.05 deg,
# with an angular integral constraint in 0.11 deg pixels
python scripts/measure_pk.py 2 --cutout fs2_fdfc --ra-range 300 60 --assigned --theta-cut 0.05 --aic-nside 512
```
- `--ra-range` selects one field (a range through RA = 0 is given as MIN > MAX). The spring field consists of two
  pieces with unrelated structure, RA 100-177 and RA 177-260; measure them separately.
- `--assigned` uses the galaxies with a fibre, unweighted. The randoms are weighted to follow them: by the fraction
  of galaxies with a fibre as a function of the number of covering pointings and of `FA_COMP`, and by the ratio of the
  redshift distributions of the assigned and of all galaxies. This sample lacks galaxies in dense regions.
- `--upweight` uses the galaxies with a fibre with their kNN weights (`FA_WEIGHT`), and randoms weighted by `FA_COMP` with the
  redshifts `Z_FAW` and the density `NZ_FAW`, so nothing in it depends on the galaxies without a fibre. Use it
  with `--theta-cut`: the weights restore the number of galaxies in dense regions, not the pairs closer than the
  distance over which the weights are moved. On the autumn field at 1.2 < z < 1.5 (theta-cut 0.05 deg, mean over
  0.05 < k < 0.35 h/Mpc) the monopole relative to all ELGs is 0.963 +- 0.004 with `--assigned` and 1.000 +- 0.003
  with `--upweight`; a control sample with fibres drawn at random with the completeness of the pointings gives
  1.003 +- 0.005 with `--assigned`.
- `--iip` uses the galaxies with a fibre weighted by `FA_IIP`, and randoms weighted by `FA_REACH` with the redshifts
  `Z_IIP` and the density `NZ_IIP`. Like `--upweight` it uses nothing from the galaxies without a fibre, and it is
  meant to be used with `--theta-cut`. With 32 realisations and the theta-cut the monopole agrees with that of
  `--upweight` to 1% or better in all redshift bins and with all ELGs to 1.6% or better (mean of the three patches).
  Without the cut it is 1-3% low and falls with k, as with `--upweight`: fibres of targets closer than about
  0.03 deg are not assigned independently, so a weight per galaxy undercounts their pairs (by 37% below 0.003 deg;
  beyond 0.05 deg the weighted pair count is exact). The shot noise is 20-35% higher than with `--upweight`
  (`notebooks/show_pk.ipynb`).
- `--theta-cut` leaves all pairs closer than the given angle out of the estimator and of its expectation
  (`scripts/theta_cut.py`). The close-pair parts of the numerator, the Fisher matrix and the theory matrix are computed
  from pair counts of the galaxies and randoms and subtracted from the mesh-based quantities.
  The cut removes the clustering signal of small transverse separations, so the bandpowers then depend on the power
  at high k: the theory bins of `window` extend to `--theta-cut-kmax` (2 h/Mpc by default), and the model has to be
  supplied up to there. `pk_all_pairs` and `window_all_pairs` in the `.npz` file are the results without the cut.
- `--aic-nside N` adds an angular integral constraint. Fibre assignment gives every pointing the same number of
  fibres, which evens out the projected density of the sample (see `notebooks/show_fa.ipynb`); the theta-cut does not
  address that. The option ties the mean density to the data in every HEALPix pixel of resolution `N` as seen from
  the observer (512: 0.11 deg), i.e. it subtracts the mean density contrast along each line of sight, and the Fisher
  and theory matrices model this (`add_AIC` in `PolyBin3D-PFS`). A modulation of the density across the sky on scales
  above the pixel then drops out, at the price of the modes without variation along the line of sight. The shot
  noise is in this case estimated from unclustered mocks drawn from the random catalogues after the first `--nrand`.
  `tests/validate_aic.py` checks it on mocks with an injected angular modulation.
- `tests/validate_theta_cut.py` checks the pair-count expressions against PolyBin3D (single pairs, the Fisher and
  theory matrices in the limit of no cut) and the whole chain on mocks with a power spectrum known at all k.

### Correlation function of the fibre-assigned sample
```bash
# all ELGs, and the galaxies with a fibre with the kNN weights and with the IIP weights; autumn field, redshift bin 2
python scripts/calc_xi.py 2 --cutout fs2_fdfc --ra-range 300 60 --theta-cut 0.05
python scripts/calc_xi.py 2 --cutout fs2_fdfc --ra-range 300 60 --theta-cut 0.05 --upweight
python scripts/calc_xi.py 2 --cutout fs2_fdfc --ra-range 300 60 --theta-cut 0.05 --iip
```
- `--ra-range`, `--assigned`, `--upweight`, `--iip` and `--p0` select and weight galaxies and randoms exactly as in
  `measure_pk.py`. `jobs/calc_xi_local.sh` runs several redshift bins detached from the terminal.
- `--theta-cut` leaves the pairs closer than the given angle out of the galaxy-galaxy, galaxy-random and
  random-random counts. Bins of (s, mu) that lose all their pairs (mu close to 1 below about 13 Mpc/h) are left out of
  the multipoles, which are then normalized to the remaining range of mu. `xi_all_pairs` in the `.npz` file is the
  result without the cut.
- Results on the three fields (`notebooks/show_xi.ipynb`): between 8 and 40 Mpc/h the monopole of both weighted
  samples agrees with that of all ELGs to 1.5% or better in every redshift bin (scatter of the fields 0.3-2%), with
  or without the cut. Below 8 Mpc/h the cut is needed with either weight: with all pairs the quadrupole of the
  first bin (s < 4 Mpc/h) is 0.3-0.6 of that of all ELGs. The monopole of the first bin is 1-7% low in all cases.
- The radial integral constraint changes s^2 xi_l at 100 Mpc/h by 1 to 4 (Mpc/h)^2, which is 7-16% of the monopole
  around the BAO peak.

## DR1 forecast

Power spectrum multipoles of the first data release and their Gaussian covariance: the fibre assignment is run on the
pointings that were actually observed, and the galaxies with a fibre are measured.

```bash
# 1. DR1 pointings from the observing logs of pfs_co_fa (cosmology pointings with science exposures up to --until)
#    -> output/dr1/ppcList.ecsv; prints the areas
python scripts/dr1.py --until 2026-07-31

# 2. fibre assignment on these pointings (run "dr1", about 15 min), catalogue and randoms -> catalogs/dr1/
python scripts/make_fa_input.py --name dr1 --ppc-list output/dr1/ppcList.ecsv
netflow-env/bin/python scripts/run_fa.py dr1
python scripts/merge_fa.py dr1
python scripts/make_catalogue.py --cutout dr1 --fa dr1
python scripts/make_random.py --cutout dr1 --fa dr1

# 3. clustering signal for the covariance, from the full-survey measurements in output/fs2_fdfc
#    -> output/dr1/pk_fiducial_<zmin>-<zmax>.dat
python scripts/dr1_forecast.py fiducial

# 4. power spectrum, window and Gaussian covariance of each piece and redshift bin (hours per run; resumes from its cache)
setsid nohup jobs/dr1_local.sh > logs/dr1/dr1_local.log 2>&1 < /dev/null &

# 5. bandpowers, errors, signal-to-noise -> output/dr1/forecast_<zmin>-<zmax>.npz and .png;
#    notebooks/show_dr1_forecast.ipynb shows the results
python scripts/dr1_forecast.py report

# 6. correlation function multipoles of each piece and redshift bin (about a minute per run), then the two pieces
#    combined -> output/dr1/xi_ell_<zmin>-<zmax>_dr1.dat and .npz
jobs/dr1_xi_local.sh > logs/dr1/dr1_xi_local.log 2>&1
python scripts/dr1_forecast.py xi
```

- DR1 has two pieces, in the spring field (RA 129-148) and in the autumn field. They are thin strips (about 2.4 deg
  wide) in independent volumes of the mock; they are measured separately (`--ra-range 100 177` and `300 60`) and
  combined by inverse-variance weighting.
- The sample is the galaxies with a fibre with their kNN weights (`--upweight --theta-cut 0.05`, see above). The report
  compares its bandpowers with those of all ELGs of the full survey mock measured with the same cut (`pk`, not
  `pk_all_pairs`: the cut lowers the monopole by a nearly constant amount).
- `measure_pk.py --n-cov N --pk-cov FILE` computes the covariance with PolyBin3D for the mask, weights and radial
  integral constraint of the sample, for the clustering signal in `FILE` plus the shot noise. It has no non-Gaussian
  terms (trispectrum, super-sample covariance). `tests/validate_cov.py` checks it against the scatter of 300 Gaussian
  mocks in a thin strip.
- The correlation function (`calc_xi.py --upweight --theta-cut 0.05`, corrected for the radial integral constraint)
  has no covariance yet. The pieces are combined with their number of pairs at each separation as weight. All ELGs
  under the DR1 pointings are measured as well, with the FKP weights of the sample (`--p0 4190`, tag `fkpmatched`):
  they share its volume, so the difference shows the effect of the fibre assignment without cosmic variance. On DR1
  the correction for the radial integral constraint is as large as the BAO feature around 100 Mpc/h; compare a model
  through `window` of the `.npz` file.
- Not included: redshift failures, line misidentification and ancillary targets.

## Contribution
Please contribute by through forking, as described in https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project
