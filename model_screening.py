#!/usr/bin/env python3
"""Generate static 3D model screening from initialized Yambo 5.3 SAVE.
Requires numpy and netCDF4. Initial supported target: Yambo 5.3.0
Supports Cappellini et al., Phys. Rev. B 47, 9892–9895 (1993),
and the diagonal Gaussian model used in VASP mBSE.

@Author: Surender Kumar, surender.kumar@uni-jena.de
"""
import argparse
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
HA2EV = 27.2113834  # Yambo mod_units.F


def epsilon_3d(Q, kappa, density, alpha=1.5, constant=False):
    if constant or kappa == 1:
        return np.full_like(Q, kappa, dtype=float)
    n = density * BOHR_ANG**3
    kf = (3*np.pi**2*n)**(1/3)
    return 1 + 1/(1/(kappa-1) + alpha*Q**2/(4*kf/np.pi) + Q**4/(16*np.pi*n))


def vasp_mbse_screening(Q, kappa, lambda_ang_inv):
    """Return dielectric epsilon and Yambo epsilon^-1 - 1 for VASP mBSE.

    Q is the Cartesian magnitude |q+G| in bohr^-1 (including 2*pi).
    lambda_ang_inv is HFSCREEN in angstrom^-1. AEXX = 1/kappa.
    The Gaussian is diagonal in G,G'; it does not model microscopic
    off-diagonal local-field screening.
    """
    Q = np.asarray(Q, dtype=float)
    if not np.isfinite(kappa) or kappa < 1:
        raise ValueError('Require finite kappa >= 1')
    if not np.isfinite(lambda_ang_inv) or lambda_ang_inv <= 0:
        raise ValueError('Require finite positive lambda_ang_inv')
    if not np.isfinite(Q).all() or np.any(Q < 0):
        raise ValueError('Q must contain finite nonnegative magnitudes')
    lambda_bohr_inv = lambda_ang_inv * BOHR_ANG
    with np.errstate(over='ignore'):
        x = (0.5 * Q / lambda_bohr_inv)**2
    a = 1 / kappa
    # Stable near Q=0 and at large Q. Keep X directly rather than
    # subtracting 1 from an inverse dielectric already rounded to 1.
    inv = a - (1 - a) * np.expm1(-x)
    diag = -(1 - a) * np.exp(-x)
    return 1 / inv, diag


def screening_values(Q, c):
    """Return epsilon and the diagonal Yambo X matrix elements."""
    if c.get('model', 'cappellini') == 'vasp_mbse':
        return vasp_mbse_screening(Q, c['kappa'], c['lambda_ang_inv'])
    eps = epsilon_3d(Q, c['kappa'], c.get('density_ang3'), c['alpha'], c['constant'])
    return eps, 1/eps - 1


def read_config(path):
    with path.open('rb') as f:
        data = tomllib.load(f)
    if set(data) != {'screening'} or not isinstance(data['screening'], dict):
        raise ValueError('Expected one [screening] table')
    c = data['screening']
    allowed = {'material', 'save', 'output', 'ngvectors', 'kappa', 'density_ang3',
               'alpha', 'constant', 'xc_label', 'compression', 'model', 'lambda_ang_inv'}
    if set(c) - allowed:
        raise ValueError(f'Unknown keys: {sorted(set(c)-allowed)}')
    for key in ('output', 'ngvectors', 'kappa', 'xc_label'):
        if key not in c:
            raise ValueError(f'Missing {key}')
    for key, default in [('material', path.stem), ('save', 'SAVE')]:
        c.setdefault(key, default)
    for key in ('material', 'save', 'output', 'xc_label'):
        if not isinstance(c[key], str) or not c[key].strip():
            raise ValueError(f'{key} must be a nonempty string')
    c['xc_label'].encode('ascii')
    if len(c['xc_label']) > 100:
        raise ValueError('xc_label must be at most 100 ASCII characters')
    c.setdefault('model', 'cappellini')
    if not isinstance(c['model'], str) or c['model'] not in ('cappellini', 'vasp_mbse'):
        raise ValueError("model must be 'cappellini' or 'vasp_mbse'")
    c.setdefault('constant', False)
    c.setdefault('compression', 0)
    if type(c['ngvectors']) is not int or c['ngvectors'] < 1:
        raise ValueError('ngvectors must be a positive integer')
    if type(c['compression']) is not int or not 0 <= c['compression'] <= 9:
        raise ValueError('compression must be an integer from 0 to 9')
    if type(c['constant']) is not bool:
        raise ValueError('constant must be true or false')
    for key in ('kappa', 'alpha', 'density_ang3', 'lambda_ang_inv'):
        if key in c and (type(c[key]) not in (int, float) or not np.isfinite(c[key])):
            raise ValueError(f'{key} must be finite and numeric')
    if c['kappa'] < 1:
        raise ValueError('Require kappa >= 1')
    if c['model'] == 'vasp_mbse':
        if c['constant'] or {'alpha', 'density_ang3'} & c.keys():
            raise ValueError('vasp_mbse requires constant=false and does not use alpha or density_ang3')
        if 'lambda_ang_inv' not in c or c['lambda_ang_inv'] <= 0:
            raise ValueError('vasp_mbse requires positive lambda_ang_inv (HFSCREEN in angstrom^-1)')
    else:
        if 'lambda_ang_inv' in c:
            raise ValueError("lambda_ang_inv requires model='vasp_mbse'")
        c.setdefault('alpha', 1.5)
        if c['alpha'] < 0 or ('density_ang3' in c and c['density_ang3'] <= 0):
            raise ValueError('Require alpha >= 0 and positive density')
        if not c['constant'] and c['kappa'] > 1 and 'density_ang3' not in c:
            raise ValueError('Cappellini requires density_ang3')
    for key in ('save', 'output'):
        c[key] = path.resolve().parent / c[key]
    return c


def read_save(save, ng, Dataset):
    # io_DB1.F and io_QINDX.F yambo.
    with Dataset(str(save/'ns.db1')) as d:
        d.set_auto_maskandscale(False)
        dim = np.asarray(d['DIMENSIONS'][:], dtype=float).ravel()
        alat = np.asarray(d['LATTICE_PARAMETER'][:], dtype=float).ravel()
        g = np.asarray(d['G-VECTORS'][:], dtype=float).T
        wf = int(np.asarray(d['WF_G_COMPONENTS'][:]).item())
    with Dataset(str(save/'ndb.kindx')) as d:
        d.set_auto_maskandscale(False)
        def scalar(name):
            return int(np.asarray(d[name][:]).item())
        version = np.asarray(d['HEAD_VERSION'][:], dtype=int).ravel()
        revision = scalar('HEAD_REVISION')
        serial = scalar('SERIAL_NUMBER')
        spin = np.asarray(d['SPIN_VARS'][:], dtype=int).ravel()
        nk, nkbz = scalar('nXkibz'), scalar('nXkbz')
        nq, nqbz = scalar('q_nibz'), scalar('q_nbz')
        uniform = scalar('Xk_grid_is_uniform')
        q = np.asarray(d['Qpts'][:], dtype=float).T
        gpl = scalar('HEAD_GPL_REVISION') if 'HEAD_GPL_REVISION' in d.variables else None
    if tuple(version) != (5, 3, 0) or revision != 23927:
        raise ValueError(f'Untested Yambo schema: {version}, revision {revision}')
    if len(dim) < 17 or serial != int(dim[0]) or tuple(spin) != (int(dim[12]), int(dim[11])):
        raise ValueError('SAVE DB1 and kindx serial/spin metadata disagree')
    # Yambo SPIN_VARS = (n_sp_pol, n_spinor). Allow scalar and SOC spinors.
    if tuple(spin) not in ((1, 1), (1, 2)) or abs(dim[13]) > 1e-8:
        raise ValueError(f'Require one spin polarization, one or two spinor components, and zero temperature; SPIN_VARS={tuple(spin)}, temperature={dim[13]}')
    if not uniform or nk != int(dim[6]) or min(nk, nkbz, nq, nqbz, wf) < 1:
        raise ValueError('Require initialized full uniform grids')
    if alat.shape != (3,) or not np.all(np.isfinite(alat)) or np.any(alat <= 0):
        raise ValueError('Invalid lattice parameters')
    if g.ndim != 2 or g.shape != (int(dim[7]), 3) or q.shape != (nq, 3) or ng > len(g):
        raise ValueError('Invalid G/q geometry or insufficient G-vectors')
    if not np.isfinite(g).all() or not np.isfinite(q).all():
        raise ValueError('Nonfinite reciprocal vectors')
    if not np.allclose(g[0], 0, atol=1e-7, rtol=0) or not np.allclose(q[0], 0, atol=1e-7, rtol=0):
        raise ValueError('Expected Gamma as the first G and q')
    # Preserve the native order; do not sort equal-energy shells independently.
    norms = np.linalg.norm(g/alat, axis=1)*2*np.pi
    if np.any(np.diff(norms) < -1e-5):
        raise ValueError('DB1 G-vectors are not shell ordered; inspect Yambo setup')
    if ng < len(g) and abs(norms[ng]-norms[ng-1]) <= 1e-5:
        raise ValueError('ngvectors splits a G shell; use an actual Yambo shell size')
    return dict(g=g[:ng], q=q, alat=alat, version=version, revision=revision,
                serial=serial, spin=spin, nk=nk, nkbz=nkbz, nq=nq, nqbz=nqbz,
                wf=wf, nb=int(dim[5]), gpl=gpl,
                vnl=int(any((save/name).is_file() for name in ('ns.kb_pp_pwscf','ns.kb_pp'))))


def put(db, name, data, dtype='f4'):
    data = np.asarray(data, dtype=dtype)
    dims = tuple(f'D_{n:010d}' for n in data.shape)
    for key, n in zip(dims, data.shape):
        if key not in db.dimensions:
            db.createDimension(key, n)
    db.createVariable(name, dtype, dims)[:] = data


def put_string(db, name, s):
    put(db, name, np.frombuffer(s.encode('ascii').ljust(100, b' '), dtype='S1').reshape(1,100), 'S1')


def write_header(path, c, m, Dataset):
    # io_header.F / variables_X.F / io_X.F, yamboo.
    ng = len(m['g'])
    with Dataset(str(path), 'w', format='NETCDF4_CLASSIC') as db:
        for name, value in {
            'HEAD_VERSION': m['version'], 'HEAD_REVISION': [m['revision']],
            'SERIAL_NUMBER': [m['serial']], 'SPIN_VARS': m['spin'],
            'HEAD_R_LATT': [m['nq'],m['nqbz'],m['nk'],m['nkbz']],
            'HEAD_WF': [m['wf']], 'HEAD_QPT': m['q'].T,
            'FRAGMENTED': [1], 'TEMPERATURES': [0,-1/HA2EV],
            'X_PARS_1': [ng,1,m['nb'],-1/HA2EV,-1/HA2EV],
            'X_DRUDE': [0,0],
            'X_PARS_3': [100,0,m['vnl'],1,0,0,0,0,-1,0],
            'X_RL_vecs': m['g'].T,
        }.items():
            put(db, name, value)
        if m['gpl'] is not None:
            put(db, 'HEAD_GPL_REVISION', [m['gpl']])
        for name, value in {'CUTOFF':'none', 'GAUGE':'length',
                            'Xs_energies_xc_KIND':c['xc_label'],
                            'Xs_wavefunctions_xc_KIND':c['xc_label'],
                            'X_Time_ordering':'T', 'X_TDDFT_KERNEL':'HARTREE',
                            'X_OPTICAL_AVERAGE':'none'}.items():
            put_string(db, name, value)


def write_fragment(path, iq, diag, compression, Dataset):
    ng = len(diag)
    damping = 0.001/HA2EV
    with Dataset(str(path), 'w', format='NETCDF4_CLASSIC') as db:
        put(db, f'FREQ_PARS_sec_iq{iq}', [iq,0,0,damping,damping,1])
        put(db, f'FREQ_sec_iq{iq}', [[0,damping]])
        dims = tuple(f'D_{n:010d}' for n in (1,ng,ng,2))
        for name, n in zip(dims, (1,ng,ng,2)):
            if name not in db.dimensions:
                db.createDimension(name, n)
        # Explicit zeros (no masked fill values)
        rows = min(ng, max(1, 2**20//max(ng,1)))
        var = db.createVariable(f'X_Q_{iq}', 'f4', dims, zlib=bool(compression),
                                complevel=compression, chunksizes=(1,min(rows,128),min(ng,128),2))
        for start in range(0,ng,rows):
            stop = min(start+rows,ng)
            b = np.zeros((stop-start,ng,2),dtype=np.float32)
            b[np.arange(stop-start),np.arange(start,stop),0] = diag[start:stop]
            var[0,start:stop,:,:] = b
    with Dataset(str(path)) as db:
        db.set_auto_maskandscale(False)
        var = db[f'X_Q_{iq}']
        for start in range(0,ng,rows):
            stop = min(start+rows,ng)
            expected = np.zeros((stop-start,ng,2),dtype=np.float32)
            expected[np.arange(stop-start),np.arange(start,stop),0] = diag[start:stop]
            if not np.array_equal(var[0,start:stop,:,:],expected):
                raise ValueError(f'Read-back verification failed: {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('--check', action='store_true', help='validate SAVE and input without writing')
    a = p.parse_args()
    from netCDF4 import Dataset
    c = read_config(a.config)
    out = c['output']
    if out.exists() or out.is_symlink():
        raise ValueError('Output already exists; choose a fresh directory')
    m = read_save(c['save'], c['ngvectors'], Dataset)
    print(f"SAVE: {m['nq']} q-points, {len(m['g'])} G-vectors, {m['nb']} bands")
    if a.check:
        return
    out.mkdir()
    try:
        write_header(out/'ndb.em1s',c,m,Dataset)
        diag_head = []
        for iq, q in enumerate(m['q'],1):
            Q = np.linalg.norm(2*np.pi*(q+m['g'])/m['alat'],axis=1)
            eps, x_diag = screening_values(Q, c)
            if (not np.isfinite(eps).all() or np.any(eps < 1)
                    or not np.isfinite(x_diag).all()
                    or np.any(x_diag < -1) or np.any(x_diag > 0)):
                raise ValueError('Invalid model dielectric function')
            diag = x_diag.astype(np.float32)
            write_fragment(out/f'ndb.em1s_fragment_{iq}',iq,diag,c['compression'],Dataset)
            diag_head.append((iq,Q[0],eps[0],diag[0]))
        np.savetxt(out/'model_head.dat',diag_head,header='iq |q|_bohr^-1 epsilon_00 X_00')
        shutil.copyfile(a.config,out/'screening_input.toml')
        parameters = {**c, 'nq': m['nq'], 'yambo_revision': m['revision'],
                      'source': 'initialized SAVE (no RPA)'}
        if c['model'] == 'vasp_mbse':
            parameters.update(lambda_bohr_inv=c['lambda_ang_inv'] * BOHR_ANG,
                              aexx=1/c['kappa'],
                              dielectric_matrix='diagonal',
                              reference='https://vasp.at/wiki/Improving_the_dielectric_function')
        (out/'model_parameters.json').write_text(json.dumps(parameters,default=str,indent=2)+'\n')
    except Exception:
        print(f'Generation failed: {out} is incomplete. Do not use it.',file=sys.stderr)
        raise
    print(f'Created {out} without RPA; Gamma epsilon = {diag_head[0][2]:.8g}')


if __name__ == '__main__':
    main()
