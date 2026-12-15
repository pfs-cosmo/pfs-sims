# PFS Flagship Mocks

PFS Flagship Mocks are based on Euclid Flagship2 ([Euclid Collaboration](https://arxiv.org/abs/2405.13495)).

## Description
The catalogues are in FITS binary table format. All data files are placed under `data/`:

```
data/
├── FS2_PFS_Targets.fits              Parent target catalogue (octant)
├── FS2_DM_M200c1e11.fits             Dark matter halo catalogue (octant)
├── 30x30deg2_cutout/                 30×30 deg² cutout (145 < RA < 175), with RSD
│   ├── FS2_PFS_ELG_catalogue.fits
│   └── FS2_PFS_random_00.fits ... FS2_PFS_random_49.fits
├── 30x30deg2_cutout_noRSD/           30×30 deg² cutout (145 < RA < 175), without RSD
│   ├── FS2_PFS_ELG_catalogue.fits
│   └── FS2_PFS_random_00.fits ... FS2_PFS_random_49.fits
├── 30x30deg2_cutout2/                30×30 deg² cutout (175 < RA < 205), with RSD
│   ├── FS2_PFS_ELG_catalogue.fits
│   └── FS2_PFS_random_00.fits ... FS2_PFS_random_49.fits
└── fs2_fdfc/                         HSC footprint, with fibre assignment
    ├── FS2_PFS_ELG_catalogue.fits
    ├── FS2_PFS_random_00.fits ... FS2_PFS_random_49.fits
    └── fa/
        ├── fa_result_v0.fits         Fibre assignment of all targets
        └── fa_probability.fits       Assignment counts over 32 realisations
```

- `FS2_PFS_Targets.fits` (4.3 GB): Parent target catalogue (~28.7M galaxies) from the [Euclid FS2 simulation on CosmoHub](https://cosmohub.pic.es/catalogs/353) before selection cuts.
- `FS2_DM_M200c1e11.fits` (105 GB): Dark matter halo catalogue of the Euclid FS2 octant lightcone (1,146,481,739 haloes) with `m200c` > 10<sup>11</sup> M<sub>☉</sub>/h.
- `FS2_PFS_ELG_catalogue.fits` (76 MB): ELG target catalogue (~3.2M galaxies) after colour/magnitude and [OII] flux selection, cut out to a 30×30 deg² region.
- `FS2_PFS_random_NN.fits` (50 files, 50 MB each): Random catalogues matching the geometry and redshift distribution of the ELG catalogue.

The three cutout directories provide the same selection. `30x30deg2_cutout/` and `30x30deg2_cutout_noRSD/` cover the same region with and without redshift-space distortions, and `30x30deg2_cutout2/` covers the adjacent region in RA. All cutouts span 0 < DEC < 30.

| Directory | RA range [deg] | Redshift `Z` |
|-----------|----------------|--------------|
| `30x30deg2_cutout/` | 145 < RA < 175 | Observed redshift, i.e. peculiar-velocity RSD **included** |
| `30x30deg2_cutout_noRSD/` | 145 < RA < 175 | True redshift, i.e. real space, RSD **not applied** |
| `30x30deg2_cutout2/` | 175 < RA < 205 | Observed redshift, i.e. peculiar-velocity RSD **included** |

## HSC footprint with fibre assignment (`fs2_fdfc/`)
`fs2_fdfc/` holds the ELGs on the footprint of the PFS cosmology survey, with the PFS fibre assignment simulated on them.

- `FS2_PFS_ELG_catalogue.fits` (212 MB): all 3,595,760 ELGs of the footprint (same selection as the cutouts); 1,942,752 of them got a fibre (`FA_ASSIGNED`).
- `FS2_PFS_random_NN.fits` (50 files, 165 MB each): random catalogues of the same footprint, each with as many points as the ELG catalogue.
- `fa/fa_result_v0.fits` (192 MB): result of the fibre assignment for all 5,484,117 targets of the footprint, ELGs and the other FS2 targets.
- `fa/fa_probability.fits` (55 MB): number of realisations, out of 32, in which each target got a fibre.

**Footprint.** The HSC full-depth full-colour area, observed with the real pointings of the PFS cosmology survey: 1698 pointings, 984 deg². HectoMap has no pointings and is not included.

**Placement of FS2.** The PFS fields straddle the equator, which is an edge of the FS2 octant, so the FS2 galaxies are rotated on the sky to lie under the fields. `RA` and `DEC` are these rotated positions; redshifts are unchanged. The fields consist of three pieces that are independent volumes of FS2:

| Piece | RA range [deg] | ELGs | with a fibre |
|-------|----------------|------|--------------|
| Autumn | 300 < RA < 60 (through 0) | 1,523,045 | 827,046 |
| Spring west | 100 < RA < 177 | 1,024,129 | 548,719 |
| Spring east | 177 < RA < 260 | 1,048,586 | 566,987 |

The spring field is too long for a single rotation within the octant; its two pieces join at RA = 177 and their structures are unrelated there. Measure clustering in each piece separately.

**Fibre assignment.** The assignment is computed with netflow, the fibre-assignment code of the survey, over all FS2 targets in the footprint (not only the ELGs). Each pointing reserves 400 sky fibres and up to 100 flux standards, as in the real observations; there are no ancillary targets. netflow is run with 32 random seeds, which give equally valid assignments of the same survey; seed 0 is taken as the observation (`FA_ASSIGNED`, `fa_result_v0.fits`), and the others enter through `FA_PROB`.

**How to use.**
- All ELGs: the whole catalogue with `Z` and `NZ`, and the randoms with `Z` and `NZ`.
- Galaxies with a fibre: `FA_ASSIGNED == True`. They under-represent dense regions, because the chance to get a fibre falls with the density of targets. Two weightings correct for it, using nothing from the galaxies without a fibre:
  - kNN weights: galaxies weighted by `FA_WEIGHT` with density `NZ_FAW`; randoms weighted by `FA_COMP`, with redshift `Z_FAW` and density `NZ_FAW`.
  - Inverse-probability weights: galaxies weighted by `FA_IIP` with density `NZ_IIP`; randoms weighted by `FA_REACH`, with redshift `Z_IIP` and density `NZ_IIP`.

  Both restore the number of galaxies in dense regions, not the pairs of galaxies closer than about 0.05 deg; leave those pairs out of the measurement (angular cut).

## Notes
The catalogues contain galaxies which pass colour/magnitude/flux cuts. The current threshold of [OII] flux is S/N > 7.

In `fs2_fdfc/`, `RA` and `DEC` are rotated positions (see above), so the ELGs cannot be matched to the parent catalogue by position. `TARGET_ROW` in `fa/` is the row number in `FS2_PFS_Targets.fits` (counted from 0).

The halo catalogue is a single ~105 GB file; a resumable download client (e.g. `wget -c` or `curl -C -`) is recommended.

## Data columns

### ELG catalogue and random catalogues

| Column | Type | Description |
|--------|------|-------------|
| `RA` | float32 | Right Ascension [deg] |
| `DEC` | float32 | Declination [deg] |
| `Z` | float32 | Redshift (observed in `30x30deg2_cutout/` and `30x30deg2_cutout2/`, true in `30x30deg2_cutout_noRSD/`) |
| `NZ` | float32 | Galaxy number density n(z) |
| `ID` | int64 | Halo ID, corresponding to `halo_id` in the parent catalogue (ELG catalogue only) |

`ID` is not unique, because galaxies in the same halo share it. To match individual galaxies to the parent catalogue, use `ID` together with `RA` and `DEC` (not possible in `fs2_fdfc/`, whose positions are rotated).

### Additional columns in `fs2_fdfc/`: ELG catalogue

| Column | Type | Description |
|--------|------|-------------|
| `FA_ASSIGNED` | bool | True if the galaxy got a fibre (seed 0) |
| `FA_NCOVER` | int16 | Number of pointings whose field of view contains the galaxy |
| `FA_COMP` | float32 | Chance to get a fibre as fixed by the pointings alone: from the position in the focal plane of each covering pointing (gaps between spectrograph sectors, dead fibres) |
| `FA_WEIGHT` | float32 | kNN weight of a galaxy with a fibre (zero without one): its `FA_COMP` plus an equal share of the `FA_COMP` of each target without a fibre among whose four nearest targets with a fibre it is |
| `NZ_FA` | float32 | Number density of the galaxies with a fibre at the redshift of the galaxy |
| `NZ_FAW` | float32 | Number density of all ELGs estimated from the galaxies with a fibre alone (histogram weighted by `FA_WEIGHT`, divided by the mean `FA_COMP` of the targets) |
| `FA_PROB` | float32 | Fraction of the 32 realisations in which the galaxy got a fibre |
| `FA_IIP` | float32 | Inverse-probability weight of a galaxy with a fibre, 1/`FA_PROB` (zero without one) |
| `FA_REACH` | float32 | Chance that a target at the position can get a fibre at all |
| `NZ_IIP` | float32 | As `NZ_FAW`, with the weights `FA_IIP` and the mean `FA_REACH` of the targets |

### Additional columns in `fs2_fdfc/`: random catalogues

| Column | Type | Description |
|--------|------|-------------|
| `NZ_FA` | float32 | Number density of the galaxies with a fibre at the redshift `Z` |
| `FA_NCOVER` | int16 | Number of pointings whose field of view contains the point |
| `FA_COMP` | float32 | As in the ELG catalogue |
| `Z_FAW` | float32 | Redshift of a galaxy with a fibre, drawn in proportion to its `FA_WEIGHT` |
| `NZ_FAW` | float32 | `NZ_FAW` of the ELG catalogue at `Z_FAW` |
| `Z_IIP` | float32 | Redshift of a galaxy with a fibre, drawn in proportion to its `FA_IIP` |
| `NZ_IIP` | float32 | `NZ_IIP` of the ELG catalogue at `Z_IIP` |
| `FA_REACH` | float32 | As in the ELG catalogue |

`Z` and `NZ` of the randoms are drawn from all ELGs; use `Z_FAW`/`NZ_FAW` or `Z_IIP`/`NZ_IIP` with the galaxies with a fibre.

### Fibre assignment of all targets (`fs2_fdfc/fa/`)

`fa_result_v0.fits` has one row per target in the footprint (5,484,117 rows), for seed 0 (header: `FA_SEED`, `NPOINT` = 1698 pointings, `FOVRAD` = 0.705 deg).

| Column | Type | Description |
|--------|------|-------------|
| `TARGET_ROW` | int64 | Row number in `FS2_PFS_Targets.fits` (counted from 0) |
| `RA` | float64 | Right Ascension after the rotation [deg] |
| `DEC` | float64 | Declination after the rotation [deg] |
| `NCOVER` | int16 | Number of pointings whose field of view (a hexagon of circumradius 0.705 deg) contains the target |
| `ASSIGNED` | bool | True if the target got a fibre |
| `PPC` | int32 | Index of the pointing that gave the fibre in the PFS pointing list, −1 if not assigned |
| `COBRA` | int32 | Fibre positioner (cobra) number, 0 if not assigned |

`fa_probability.fits` has the same rows in the same order (header: `NREAL` = 32, `SEEDS`).

| Column | Type | Description |
|--------|------|-------------|
| `TARGET_ROW` | int64 | Row number in `FS2_PFS_Targets.fits` |
| `NASSIGNED` | int16 | Number of realisations in which the target got a fibre |

### Parent catalogue (`FS2_PFS_Targets.fits`)

| Column | Type | Description |
|--------|------|-------------|
| `halo_id` | int64 | Halo ID |
| `galaxy_id` | int64 | Galaxy ID |
| `kind` | int8 | Galaxy type [0=CENTRAL; 1=SATELLITE; 2=QSO; 3=HIGH REDSHIFT] |
| `ra_gal` | float32 | Right Ascension [deg] |
| `dec_gal` | float32 | Declination [deg] |
| `true_redshift_gal` | float32 | True redshift |
| `observed_redshift_gal` | float32 | Observed redshift |
| `x_gal` | float32 | Comoving x-coordinate [Mpc/h] |
| `y_gal` | float32 | Comoving y-coordinate [Mpc/h] |
| `z_gal` | float32 | Comoving z-coordinate [Mpc/h] |
| `vx_gal` | float32 | Peculiar velocity x-component [km/s] |
| `vy_gal` | float32 | Peculiar velocity y-component [km/s] |
| `vz_gal` | float32 | Peculiar velocity z-component [km/s] |
| `r_gal` | float32 | Distance from halo centre [Mpc/h] |
| `vlos_gal_in_halo` | float32 | Line-of-sight velocity within halo [km/s] |
| `log_stellar_mass` | float32 | log10(M★/M☉) |
| `log_sfr` | float32 | log10(SFR / [M☉ yr⁻¹]) |
| `logf_o2_model1` | float32 | log10([OII] flux, model 1, intrinsic) [erg/s/cm²] |
| `logf_o2_model1_ext` | float32 | log10([OII] flux, model 1, dust-extincted) [erg/s/cm²] |
| `logf_o2_model3` | float32 | log10([OII] flux, model 3, intrinsic) [erg/s/cm²] |
| `logf_o2_model3_ext` | float32 | log10([OII] flux, model 3, dust-extincted) [erg/s/cm²] |
| `subaru_hsc_i2_el_model3_ext` | float32 | HSC i2-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `subaru_hsc_g_el_model3_ext` | float32 | HSC g-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `subaru_hsc_r2_el_model3_ext` | float32 | HSC r2-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `subaru_hsc_y_el_model3_ext` | float32 | HSC y-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `subaru_hsc_z_el_model3_ext` | float32 | HSC z-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `mag_i2` | float64 | HSC i2-band AB magnitude |
| `mag_g` | float64 | HSC g-band AB magnitude |
| `mag_r2` | float64 | HSC r2-band AB magnitude |
| `mag_z` | float64 | HSC z-band AB magnitude |
| `mag_y` | float64 | HSC y-band AB magnitude |

### Dark matter halo catalogue (`FS2_DM_M200c1e11.fits`)

Extracted from the CosmoHub table `euclid_fs2_halo_dr_v1_0` with `m200c > 1e11`.
Positions are comoving Cartesian coordinates of the octant lightcone (all coordinates positive).

| Column | Type | Description |
|--------|------|-------------|
| `halo_id` | int64 | Halo ID |
| `pid` | int64 | ID of the parent halo (−1 for distinct haloes) |
| `mvir` | float32 | Virial mass [M☉/h] |
| `rvir` | float32 | Virial radius [kpc/h] |
| `vmax` | float32 | Maximum circular velocity [km/s] |
| `rvmax` | float32 | Radius at which the circular velocity peaks [kpc/h] |
| `vrms` | float32 | Velocity dispersion [km/s] |
| `x` | float32 | Comoving x-coordinate [Mpc/h] |
| `y` | float32 | Comoving y-coordinate [Mpc/h] |
| `z` | float32 | Comoving z-coordinate [Mpc/h] |
| `vx` | float32 | Peculiar velocity x-component [km/s] |
| `vy` | float32 | Peculiar velocity y-component [km/s] |
| `vz` | float32 | Peculiar velocity z-component [km/s] |
| `m200c` | float32 | Mass within 200× critical density [M☉/h] |
| `m200b` | float32 | Mass within 200× background density [M☉/h] |
| `m500c` | float32 | Mass within 500× critical density [M☉/h] |
| `m2500c` | float32 | Mass within 2500× critical density [M☉/h] |
| `rs` | float32 | NFW scale radius [kpc/h] |
| `jx` | float32 | Angular momentum x-component [(M☉/h)(Mpc/h)(km/s)] |
| `jy` | float32 | Angular momentum y-component [(M☉/h)(Mpc/h)(km/s)] |
| `jz` | float32 | Angular momentum z-component [(M☉/h)(Mpc/h)(km/s)] |

Note that `m500c` and `m2500c` are zero for haloes where the corresponding overdensity radius is not resolved. The FITS file carries no `TUNIT` keywords; the units above follow the Rockstar convention adopted by the Euclid FS2 halo data release.

## Change log
- `v0.6` (16/12/2026): Added the `fs2_fdfc/` catalogues on the PFS survey footprint (HSC FDFC area) with fibre assignment, and the fibre-assignment results of all targets.
- `v0.5` (02/11/2026): Added the `30x30deg2_cutout2/` cutout catalogues (175 < RA < 205) and the `ID` column in the ELG catalogues.
- `v0.4` (30/07/2026): Added the dark matter halo catalogue and the no-RSD cutout catalogues. All data files are reorganised under `data/`.
- `v0.3.1` (25/06/2026): The target selection and the [OII] flux cut is updated.
- `v0.3` (16/06/2026): The parent catalogue is switched to Euclid FS2
- `v0.2` (19/08/2025): Added selection flag and galaxy type with refined colour and flux cuts
- `v0.1` (16/06/2025): Initial release

## Contact
Ken Osato (`ken.osato@chiba-u.jp`)
