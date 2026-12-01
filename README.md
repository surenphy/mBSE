# mBSE

Analytical, diagonal dielectric screening for bulk Bethe–Salpeter equation (BSE) calculations with Yambo.

**RPA-free workflow:** DFT → `p2y` → Yambo initialization → mBSE → Yambo BSE. No RPA screening calculation or `ndb.em1s` template is required by the direct generator.

## Requirements

- Quantum ESPRESSO, Yambo 5.3.0 revision 23927 (the current direct-writer schema target).
- Python 3.11+ (older versions require `tomli`), NumPy and netCDF4: `pip install numpy netCDF4`.
- Initial scope: untruncated, nonmagnetic, zero-temperature 3D insulators on full uniform k/q grids, default gauge. SOC, metals and reduced-dimensional screening are not yet supported by the direct writer.

**Validation status:** the template-based model has been tested with Yambo on silicon. The new direct writer has passed local formula/configuration tests and synthetic database checks; real Yambo read-in and spectral regression are still pending. Do not treat it as a production-validated replacement until those pass.

## 1. Initialize Yambo

Run QE SCF and NSCF, then `p2y` in the QE `prefix.save` directory. Move the resulting `SAVE` directory to the calculation directory and run Yambo setup:

```bash
yambo
ls SAVE/ns.db1 SAVE/ndb.kindx
```

The direct generator reads the native G-vector order and lattice parameters from `ns.db1` and the q-point grid and compatibility metadata from `ndb.kindx`.

## 2. Configure and generate screening

Copy `generate_model_screening_direct.py` and `silicon_direct.toml` to the calculation directory. Edit the TOML:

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

Use the actual complete G-shell size in Yambo, a material-specific electronic dielectric constant and valence density (electrons/Å³). Set `xc_label` to the DFT XC description in your Yambo report. For constant dielectric screening, set `constant = true`. Paths are relative to the TOML file.

```bash
python generate_model_screening_direct.py silicon_direct.toml --check
python generate_model_screening_direct.py silicon_direct.toml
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
  1 | 8 |
%
% DipBands
  1 | 8 |
%
% BEnRange
  0.0 | 10.0 | eV
%
% BDmRange
  0.1 | 0.1 | eV
%
BEnSteps= 1000
```

Use the same model parameters, BSE bands, scissor correction, Coulomb integration and other settings as any reference calculation. Do not request more screening G-vectors than generated. Run on allocated compute resources:

```bash
export OMP_NUM_THREADS=1
mpirun -np 8 yambo -F bse_direct.in -J "BSE_DIRECT,MODEL_DIRECT" -C BSE_DIRECT
grep -E 'RD.*ndb.em1s|Game Over' BSE_DIRECT/r-*
```

Confirm Yambo reads the new model header and fragments without incompatibility errors. The spectrum is written to `BSE_DIRECT/o-BSE_DIRECT.eps_q1_haydock_bse` (energy in column 1, Im ε in column 2).

## 4. Regression test (development only)

Run the synthetic tests in the repository:

```bash
python -m unittest -v test_direct.py
```

If an existing template-based **model** database is available, compare its matrices against the direct output:

```bash
python compare_direct.py MODEL_CAPPELLINI MODEL_DIRECT
```

Optionally compare the spectra from identical BSE inputs:

```bash
python compare_direct.py MODEL_CAPPELLINI MODEL_DIRECT --spectra \
  BSE_MODEL/o-BSE_MODEL.eps_q1_haydock_bse \
  BSE_DIRECT/o-BSE_DIRECT.eps_q1_haydock_bse
```

This comparison is optional for users and requires no new RPA calculation. The original `generate_model_screening.py` and `silicon.toml` are retained as the legacy template-based reference.

## Notes

- Converge k-points, BSE bands, direct/exchange cutoffs and Coulomb integration for quantitative predictions. The example is not converged.
- The direct generator evaluates only the diagonal model entries; standard Yambo still expects a dense logical NetCDF matrix, so writing and reading remain quadratic in the screening G count.
- Use fresh BSE output directories when changing parameters or screening models to avoid reusing old kernels.
- Schema reference: Yambo source commit [1730222ea](https://github.com/yambo-code/yambo/tree/1730222ea), especially `src/io/io_DB1.F`, `io_QINDX.F`, `io_header.F`, `variables_X.F` and `io_X.F`.
