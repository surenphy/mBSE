#!/usr/bin/env python3
"""Generate a diagonal, static 3D model ndb.em1s from a compatible Yambo template.

Requires numpy and netCDF4. Classic NetCDF can also be handled by scipy.
No original databases are modified. Only fragmented, untruncated bulk screening
is supported. Run: python generate_model_screening.py material.toml
All densities in the TOML file are in Angstrom^-3. Requires Python 3.11+
(or Python 3.8+ with tomli installed).

@Author: Surender Kumar, email:surender.kumar@uni-jena.de
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

try:
    import tomllib
except ImportError:
    import tomli as tomllib

import numpy as np

BOHR_ANG = 0.529177210903


def dataset(path, mode='r'):
    try:
        from netCDF4 import Dataset
    except ImportError:
        from scipy.io import netcdf_file
        return netcdf_file(str(path), 'a' if mode == 'r+' else mode, mmap=False)
    db = Dataset(str(path), mode)
    db.set_auto_maskandscale(False)
    return db


def epsilon_3d(Q, kappa, density_ang3, alpha=1.5, constant=False):
    """Q in bohr^-1; density in Angstrom^-3; standard atomic-unit TF convention."""
    Q = np.asarray(Q, dtype=np.float64)
    if constant or kappa == 1:
        return np.full_like(Q, kappa)
    n = density_ang3 * BOHR_ANG**3
    kf = (3*np.pi**2*n)**(1/3)
    qtf2 = 4*kf/np.pi
    wp2 = 4*np.pi*n
    return 1 + 1/(1/(kappa-1) + alpha*Q**2/qtf2 + Q**4/(4*wp2))


def read_geometry(save, header):
    with dataset(save / 'ns.db1') as db:
        alat = np.asarray(db.variables['LATTICE_PARAMETER'][:], dtype=float).reshape(-1)
    if alat.shape != (3,) or not np.all(np.isfinite(alat)) or np.any(alat <= 0):
        raise ValueError('Invalid LATTICE_PARAMETER; expected three positive Bohr lengths')
    with dataset(header) as db:
        v = db.variables
        ng = int(v['X_PARS_1'][0])
        G = np.asarray(v['X_RL_vecs'][:], dtype=float).T
        q = np.asarray(v['HEAD_QPT'][:], dtype=float).T
        if 'CUTOFF' not in v:
            raise ValueError('Cannot verify Coulomb cutoff: CUTOFF is absent')
        cutoff = np.asarray(v['CUTOFF'][:])
        if cutoff.dtype.kind == 'S':
            cutoff = b''.join(cutoff.ravel()).decode('ascii').strip('\x00 ')
        elif cutoff.dtype.kind == 'U':
            cutoff = ''.join(cutoff.ravel()).strip('\x00 ')
        else:
            raise ValueError('Unsupported CUTOFF encoding')
    if cutoff.lower() != 'none':
        raise ValueError(f'Only untruncated 3D databases supported; CUTOFF={cutoff!r}')
    if ng < 1 or G.shape != (ng, 3) or q.ndim != 2 or q.shape[1] != 3 or len(q) < 1:
        raise ValueError(f'Unexpected geometry: ng={ng}, G={G.shape}, q={q.shape}')
    if not np.isfinite(G).all() or not np.isfinite(q).all():
        raise ValueError('Non-finite reciprocal vectors')
    if not np.allclose(G[0], 0, atol=1e-7, rtol=0) or not np.allclose(q[0], 0, atol=1e-7, rtol=0):
        raise ValueError('Expected first G and q to be Gamma; inspect database convention')
    # Yambopy get_Coulomb uses 2*pi*(q_iku+G_iku)/alat.
    return 2*np.pi*q/alat, 2*np.pi*G/alat


def layout(var, ng):
    shape = var.shape
    if shape == (1, 2, ng, ng) and shape == (1, ng, ng, 2):
        raise ValueError('Ambiguous real/imaginary axis for ng=2; inspect ncdump manually')
    if shape == (1, 2, ng, ng):
        return 'first'
    if shape == (1, ng, ng, 2):
        return 'last'
    raise ValueError(f'Unsupported static fragment shape {shape}')


def matrix_parts(var, kind):
    if kind == 'first':
        return np.asarray(var[0, 0, :, :]), np.asarray(var[0, 1, :, :])
    return np.asarray(var[0, :, :, 0]), np.asarray(var[0, :, :, 1])


def rewrite_fragment(path, iq, diag):
    name = f'X_Q_{iq}'
    ng = len(diag)
    with dataset(path, 'r+') as db:
        var = db.variables[name]
        kind = layout(var, ng)
        dtype = matrix_parts(var, kind)[0].dtype
        if dtype.kind != 'f':
            raise ValueError(f'Expected floating point matrix in {path}')
        real = np.diag(diag).astype(dtype)
        imag = np.zeros_like(real)
        if kind == 'first':
            var[0, 0, :, :] = real
            var[0, 1, :, :] = imag
        else:
            var[0, :, :, 0] = real
            var[0, :, :, 1] = imag
    with dataset(path) as db:
        re, im = matrix_parts(db.variables[name], kind)
        if not np.array_equal(re, real) or np.any(im != 0):
            raise ValueError(f'Read-back verification failed: {path}')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_config(path):
    """One [screening] table per material; paths relative to the TOML file."""
    with path.open('rb') as f:
        data = tomllib.load(f)
    if set(data) != {'screening'} or not isinstance(data['screening'], dict):
        raise ValueError('Expected exactly one [screening] table')
    cfg = data['screening']
    allowed = {'material', 'save', 'template', 'output', 'kappa',
               'density_ang3', 'alpha', 'constant'}
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f'Unknown screening keys: {", ".join(sorted(unknown))}')
    missing = {'template', 'output', 'kappa'} - set(cfg)
    if missing:
        raise ValueError(f'Missing screening keys: {", ".join(sorted(missing))}')
    base = path.resolve().parent

    def string(key, default=None):
        value = cfg.get(key, default)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{key} must be a nonempty string')
        return value

    def number(key, default=None):
        value = cfg.get(key, default)
        if value is None:
            return None
        if type(value) not in (int, float):
            raise ValueError(f'{key} must be a number')
        return float(value)

    constant = cfg.get('constant', False)
    if type(constant) is not bool:
        raise ValueError('constant must be true or false')
    return argparse.Namespace(
        material=string('material', path.stem),
        save=base / string('save', 'SAVE'),
        template=base / string('template'),
        output=base / string('output'),
        kappa=number('kappa'), density=number('density_ang3'),
        alpha=number('alpha', 1.5), constant=constant,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path, help='TOML material input file')
    args = p.parse_args()
    try:
        a = read_config(args.config)
    except (OSError, ValueError, OverflowError) as exc:
        p.error(str(exc))
    if not np.isfinite(a.kappa) or a.kappa < 1 or not np.isfinite(a.alpha) or a.alpha < 0:
        p.error('Require finite kappa >= 1 and alpha >= 0')
    if a.density is not None and (not np.isfinite(a.density) or a.density <= 0):
        p.error('Density must be finite and positive')
    if not a.constant and a.kappa > 1 and a.density is None:
        p.error('Cappellini screening requires density_ang3 in Angstrom^-3')
    if a.output.exists() or a.output.is_symlink():
        p.error('Output already exists; choose a fresh directory')
    header = a.template / 'ndb.em1s'
    q, G = read_geometry(a.save, header)
    files = [header] + [a.template / f'ndb.em1s_fragment_{i}' for i in range(1, len(q)+1)]
    actual = set(a.template.glob('ndb.em1s_fragment_*'))
    if actual != set(files[1:]) or not all(f.is_file() for f in files):
        raise ValueError('Template must contain exactly one fragment for every header q-point')
    for iq, src in enumerate(files[1:], 1):
        with dataset(src) as db:
            layout(db.variables[f'X_Q_{iq}'], len(G))
    a.output.mkdir(parents=False, exist_ok=False)
    try:
        for f in files:
            shutil.copyfile(f, a.output / f.name)
        diagnostics = []
        for iq, qi in enumerate(q, 1):
            Q = np.linalg.norm(qi+G, axis=1)
            eps = epsilon_3d(Q, a.kappa, a.density, a.alpha, a.constant)
            diag = 1/eps - 1
            rewrite_fragment(a.output / files[iq].name, iq, diag)
            diagnostics.append((iq, Q[0], eps[0], diag[0]))
        np.savetxt(a.output/'model_head.dat', diagnostics,
                   header='iq |q|_bohr^-1 epsilon_00 X_00')
        provenance = {'model': 'constant' if a.constant else 'Cappellini 3D',
                      'material': a.material,
                      'kappa': a.kappa, 'density_angstrom^-3': a.density, 'alpha': a.alpha,
                      'ng': len(G), 'nq': len(q), 'template': str(a.template.resolve()),
                      'save': str(a.save.resolve()), 'template_header_sha256': sha256(header),
                      'ns_db1_sha256': sha256(a.save/'ns.db1')}
        shutil.copyfile(args.config, a.output/'screening_input.toml')
        (a.output/'model_parameters.json').write_text(json.dumps(provenance, indent=2)+'\n')
        with (a.output/'SHA256SUMS').open('w') as f:
            for src in files:
                f.write(f'{sha256(a.output/src.name)}  {src.name}\n')
        for f in a.output.iterdir():
            f.chmod(0o444)
        a.output.chmod(0o555)
    except Exception:
        print(f'Generation failed; incomplete output retained at {a.output}. Do not use it.', file=sys.stderr)
        raise
    print(f'Created read-only model database: {a.output} ({len(q)} q-points, {len(G)} G-vectors)')
    print(f'Gamma epsilon={diagnostics[0][2]:.8g}, X_00={diagnostics[0][3]:.8g}')
    print(f'Check with: (cd "{a.output}" && sha256sum -c SHA256SUMS)')


if __name__ == '__main__':
    main()
