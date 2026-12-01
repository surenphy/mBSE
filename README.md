# mBSE

Model dielectric screening for bulk Bethe–Salpeter equation (BSE) calculations with Yambo. The current implementation supports static, diagonal Cappellini and constant dielectric screening in 3D periodic systems.

## Requirements

- Quantum ESPRESSO and Yambo (workflow tested with Yambo 5.3).
- Python 3.11+ (or older supported Python with `tomli` installed).
- `pip install numpy netCDF4`

## Example: bulk silicon

Run the following from the calculation directory, with `generate_model_screening.py` and `silicon.toml` available. Execute MPI calculations on allocated compute resources; adjust the number of ranks for your machine.

### 1. Prepare Yambo

Complete the QE SCF and NSCF calculations with the desired k-point mesh and sufficient bands. In the QE `prefix.save` directory, run `p2y` and move the resulting `SAVE` directory into your calculation directory. Initialize Yambo:

```bash
yambo
grep "IBZ Q-points" r_setup*
```

### 2. Create a static screening template

```bash
yambo -X s -V all -F screening.in
```

Edit `screening.in`. For the silicon example, use:

```text
NGsBlkXs= 59 RL

% BndsRnXs
  1 | 8 |
%
% DipBands
  1 | 8 |
%
% QpntsRXs
  1 | 29 |
%
```

Here 29 is the number of irreducible q-points for the example 8×8×8 Si mesh; replace it with the actual number in your setup report. Include every q-point, use fragmented databases, and do not enable a spatial Coulomb cutoff.

```bash
export OMP_NUM_THREADS=1
mpirun -np 8 yambo -F screening.in -J TEMPLATE_59_NEW -C TEMPLATE_59_NEW
ls TEMPLATE_59_NEW/ndb.em1s_fragment_* | wc -l
```

The fragment count must match the number of irreducible q-points. Only a small band range is needed for this disposable template; it is not a converged RPA reference.

### 3. Generate model screening

Edit `silicon.toml` to specify the material parameters and paths:

```toml
[screening]
material = "Si"
save = "SAVE"
template = "TEMPLATE_59_NEW"
output = "MODEL_CAPPELLINI"
kappa = 11.3
density_ang3 = 0.20
alpha = 1.5
constant = false
```

`kappa` is the electronic dielectric constant and `density_ang3` is the valence electron density in electrons/Å³. Set `constant = true` for constant dielectric screening. Paths are relative to the TOML file.

```bash
python generate_model_screening.py silicon.toml
```

The script generates `ndb.em1s` and its fragments in `MODEL_CAPPELLINI`, along with diagnostic and input files. The output directory must not already exist. The original databases are not modified.

### 4. Run model BSE

```bash
yambo -o b -k sex -y h -V all -F bse.in -J "BSE_MODEL,MODEL_CAPPELLINI"
```

Edit the generated `bse.in`, for example:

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

Use a screened-interaction cutoff no larger than the actual matrix size in the template. Set the desired quasiparticle correction (if any) consistently with the reference calculation. `WehDiag` enables diagonal screened-interaction handling.

```bash
mpirun -np 8 yambo -F bse.in -J "BSE_MODEL,MODEL_CAPPELLINI" -C BSE_MODEL
grep -E 'RD.*ndb.em1s|Game Over' BSE_MODEL/r-*
```

The optical spectrum is written to `BSE_MODEL/o-BSE_MODEL.eps_q1_haydock_bse` (energy in column 1, imaginary dielectric function in column 2).

## Notes

- The numerical parameters above are starting values, not converged settings. Converge k-points, BSE bands, screening/exchange cutoffs and Coulomb integration for quantitative results.
- The current implementation requires a compatible static RPA template and retains its dense database format.
- Use fresh BSE output directories when changing parameters or screening models to avoid reusing old kernels.
