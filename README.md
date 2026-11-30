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

# 4. correlation function multipoles in redshift bin 0-4 -> output/30x30deg2_cutout/xi_ell_*.dat
python scripts/calc_xi.py 0 --nthreads 8
qsub jobs/calc_xi.sh          # all bins on a PBS cluster

# 5. power spectrum multipoles in redshift bin 0-4 -> output/30x30deg2_cutout/pk_ell_*.dat and .npz
python scripts/measure_pk.py 0 --nthreads 8
qsub jobs/measure_pk.sh       # all bins on a PBS cluster
```
The power spectrum is measured with the window-deconvolved estimator of PolyBin3D, using the copy in `PolyBin3D-PFS/`
(`pip install -e ./PolyBin3D-PFS`). The radial integral constraint is included in the normalization, because the randoms
take their redshifts from the data (`--no-ric` switches it off). The `.npz` file also holds the theory matrix `window`:
the expected bandpowers are `window @ concatenate([P_0(k_theory), P_2(k_theory), P_4(k_theory)])`, with the model
evaluated at the centers `k_theory` of the fine theory bins. The last one or two k-bins absorb power from beyond the
measured range and should not be used. `tests/validate_measure_pk.py` checks the measurement on lognormal mocks. `notebooks/measure_pk.ipynb` is the earlier nbodykit-based version of the measurement.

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
#    FA_WEIGHT (catalogue only) and NZ_FA
python scripts/make_catalogue.py --cutout fs2_fdfc --fa
python scripts/make_random.py --cutout fs2_fdfc --fa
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
- **Individual weights (`FA_WEIGHT`).** The chance to get a fibre also falls with the local density of targets
  (at a coverage of two pointings: 0.77 for a target without another one within 0.013 deg, 0.33 with seven or more),
  so the galaxies with a fibre under-represent dense regions. Each target without a fibre therefore hands its
  `FA_COMP` in equal parts to the four nearest targets with a fibre (any redshift, typically within 0.02 deg), which
  keep their own (`common.fa_weights`). The weighted galaxies with a fibre then follow all galaxies times `FA_COMP`.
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
- `--upweight` uses the galaxies with a fibre weighted by `FA_WEIGHT`, and randoms weighted by `FA_COMP`. Use it
  with `--theta-cut`: the weights restore the number of galaxies in dense regions, not the pairs closer than the
  distance over which the weights are moved. On the autumn field at 1.2 < z < 1.5 (theta-cut 0.05 deg, mean over
  0.05 < k < 0.35 h/Mpc) the monopole relative to all ELGs is 0.963 +- 0.004 with `--assigned` and 1.000 +- 0.004
  with `--upweight`; a control sample with fibres drawn at random with the completeness of the pointings gives
  1.003 +- 0.005 with `--assigned`.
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

## Contribution
Please contribute by through forking, as described in https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project
