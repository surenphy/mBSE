# mBSE

Analytical, diagonal dielectric screening for bulk Bethe–Salpeter equation (BSE) calculations with Yambo, using either the Gaussian dielectric model employed in VASP mBSE or the model of Cappellini et al., [*Phys. Rev. B* **47**, 9892–9895 (1993)](https://doi.org/10.1103/PhysRevB.47.9892).

**Workflow:** DFT → `p2y` → Yambo initialization → mBSE → Yambo BSE. No RPA screening calculation or template is required.

## Requirements

- Quantum ESPRESSO, Yambo 5.3.0.
- Python 3.11+ (older versions require `tomli`), NumPy and netCDF4: `pip install numpy netCDF4`.
- Initial scope: untruncated, nonmagnetic, zero-temperature 3D insulators on full uniform k/q grids, default gauge. Scalar and two-component SOC spinor databases are accepted; SOC integration is not yet validated. Magnetic systems, metals and reduced-dimensional screening are not supported.


## 1. Initialize Yambo

Run QE SCF and NSCF, then `p2y` in the QE `prefix.save` directory. Move the resulting `SAVE` directory to the calculation directory and run Yambo setup:

```bash
yambo
ls SAVE/ns.db1 SAVE/ndb.kindx
```

The direct generator reads the native G-vector order and lattice parameters from `ns.db1` and the q-point grid and compatibility metadata from `ndb.kindx`.

## 2. Configure and generate screening

Copy `model_screening.py` and `silicon_direct.toml` to the calculation directory. Edit the TOML:

```toml
[screening]
material = "Si"
save = "SAVE"
output = "MODEL_DIRECT"
ngvectors = 59
kappa = 11.3
density_ang3 = 0.20
alpha = 1.5
constant = false
xc_label = "Perdew, Burke & Ernzerhof(X)+Perdew, Burke & Ernzerhof(C)"
compression = 0
```

Use the actual complete G-shell size in Yambo, a material-specific electronic dielectric constant and valence density (electrons/Å³). The default `model = "cappellini"` preserves existing input files. Set `xc_label` to the DFT XC description in your Yambo report. For constant dielectric screening, set `constant = true` with the Cappellini model. Paths are relative to the TOML file.

### VASP-style mBSE (Gaussian screening)

Select `model = "vasp_mbse"` in `[screening]` to evaluate the static inverse dielectric function used in [VASP model BSE](https://vasp.at/wiki/Improving_the_dielectric_function):

$\epsilon^{-1}_{GG'}(\mathbf q)=\delta_{GG'}\left[1-(1-1/\kappa)\exp\left(-\frac{|\mathbf q+\mathbf G|^2}{4\lambda^2}\right)\right].$

Example: use `silicon_vasp_mbse.toml`, which sets

```toml
model = "vasp_mbse"
kappa = 12.048192771084338  # epsilon_inf = 1/AEXX; illustrative VASP Si AEXX=0.083
lambda_ang_inv = 1.22      # HFSCREEN in angstrom^-1
```

Internally, lambda is converted to bohr^-1 by multiplying by 0.529177210903, matching the units of the Cartesian `|q+G|` used by the generator. `kappa >= 1` and positive `lambda_ang_inv` are required. No electron-density or Cappellini alpha input is needed (remove `density_ang3` and `alpha`); `constant` must be false. Use material-specific or fitted parameters rather than treating this silicon example as universal.

Both models write the same Yambo diagonal static `X = epsilon^-1 - I` database. The VASP-style model reproduces the **screening formula**, not the complete VASP BSE calculation; Coulomb-head integration, band energies, exchange and k-grid convergence remain Yambo settings. Microscopic off-diagonal local-field effects in the screened interaction are not included.

Run `python model_screening.py silicon_vasp_mbse.toml --check` to validate the input and SAVE, then run without `--check` to generate the model database.

```bash
python model_screening.py silicon_direct.toml --check
python model_screening.py silicon_direct.toml
ls MODEL_DIRECT/ndb.em1s_fragment_* | wc -l
```

The output contains the static header, all q-point fragments and diagnostic files. The fragment count must equal the IBZ q-point count. The original SAVE is not modified; the output directory must not already exist. Start with `compression = 0` for MPI-HDF5 compatibility. Levels 1–9 enable compression; the matrix is still logically dense.

## 3. Run BSE

```bash
yambo -o b -k sex -y h -V all -F bse_direct.in -J "BSE_DIRECT,MODEL_DIRECT"
```

Edit the generated file. For example, the preliminary silicon settings are:

```text
BSENGexx= 15 Ry
BSENGBlk= 59 RL
WehDiag

% BSEBands
  2 | 7 |
%
% DipBands
  1 | 7 |
%
% BEnRange
  0.0 | 10.0 | eV
%
% BDmRange
  0.1 | 0.1 | eV
%
BEnSteps= 1000

% KfnQP_E
  0.7 | 1.0 | 1.0 |
%
```

Use the same model parameters, BSE bands, scissor correction, Coulomb integration and other settings as any reference calculation. Do not request more screening G-vectors than generated. Run on allocated compute resources:

```bash
export OMP_NUM_THREADS=1
mpirun -np 8 yambo -F bse_direct.in -J "BSE_DIRECT,MODEL_DIRECT" -C BSE_DIRECT
grep -E 'RD.*ndb.em1s|Game Over' BSE_DIRECT/r-*
```

Confirm Yambo reads the new model header and fragments without incompatibility errors. The spectrum is written to `BSE_DIRECT/o-BSE_DIRECT.eps_q1_haydock_bse` (energy in column 1, Im ε in column 2).

## 4. Regression test (development only)

Run the screening formula, input-validation, legacy-fixture, and NetCDF fragment tests:

```bash
python -m unittest discover -s tests -p test_model_screening.py -v
```

The NetCDF fragment test is skipped if `netCDF4` is not installed.


The 8×8×8 silicon benchmark (29 irreducible q-points, 59 screening G-vectors) reproduced the template-based model exactly: maximum screening matrix difference = 0, spectral RMSE = 0, and absorption peak = 4.024024 eV. The successful run used BSE bands 2–7 and dipole bands 1–7. The cause of the earlier dipole calculation issue is unresolved.

## Notes

- Converge k-points, BSE bands, direct/exchange cutoffs and Coulomb integration for quantitative predictions. The example is not converged.
- The direct generator evaluates only the diagonal model entries; standard Yambo still expects a dense logical NetCDF matrix, so writing and reading remain quadratic in the screening G count.
- Use fresh BSE output directories when changing parameters or screening models to avoid reusing old kernels.
- Schema reference: Yambo source commit [1730222ea](https://github.com/yambo-code/yambo/tree/1730222ea), especially `src/io/io_DB1.F`, `io_QINDX.F`, `io_header.F`, `variables_X.F` and `io_X.F`.
