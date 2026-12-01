#!/usr/bin/env python3
"""Compare the RPA-free screening with an existing model reference, not RPA."""
import argparse
from pathlib import Path
import numpy as np
from netCDF4 import Dataset


def geometry(path):
    with Dataset(str(path/'ndb.em1s')) as d:
        d.set_auto_maskandscale(False)
        return tuple(np.asarray(d[k][:]) for k in ('HEAD_QPT','X_RL_vecs'))


def matrix(path, iq, ng):
    with Dataset(str(path/f'ndb.em1s_fragment_{iq}')) as d:
        d.set_auto_maskandscale(False)
        x = np.asarray(d[f'X_Q_{iq}'][:])
    if ng == 2:
        raise ValueError('Ambiguous complex-axis layout for ng=2')
    if x.shape == (1,ng,ng,2):
        return x[0]
    if x.shape == (1,2,ng,ng):
        return np.moveaxis(x[0],0,-1)
    raise ValueError(f'Unsupported fragment shape {x.shape}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('direct', type=Path)
    p.add_argument('--spectra', nargs=2, type=Path, metavar=('REFERENCE','DIRECT'))
    a = p.parse_args()
    q, g = geometry(a.reference)
    q2, g2 = geometry(a.direct)
    np.testing.assert_array_equal(q,q2,err_msg='Q-points/order differ')
    np.testing.assert_array_equal(g,g2,err_msg='G-vectors/order differ')
    nq, ng = q.shape[1], g.shape[1]
    error = 0.0
    for iq in range(1,nq+1):
        ref = matrix(a.reference,iq,ng)
        direct = matrix(a.direct,iq,ng)
        if not np.isfinite(ref).all() or not np.isfinite(direct).all():
            raise ValueError(f'Nonfinite values at q={iq}')
        error = max(error,float(np.max(np.abs(ref-direct))))
    print(f'{nq} q-points, {ng} G-vectors; maximum |delta X| = {error:.8g}')
    if error > 2e-7:
        raise SystemExit('FAIL: model matrices differ')
    print('PASS: model matrices agree within single-precision tolerance')
    if a.spectra:
        ref, direct = (np.loadtxt(f) for f in a.spectra)
        np.testing.assert_allclose(ref[:,0],direct[:,0],rtol=0,atol=1e-8)
        delta = direct[:,1]-ref[:,1]
        print('Reference peak:', ref[np.argmax(ref[:,1]),0], 'eV')
        print('Direct peak:', direct[np.argmax(direct[:,1]),0], 'eV')
        print('Maximum spectral difference:', np.max(np.abs(delta)))
        print('Spectral RMSE:', np.sqrt(np.mean(delta**2)))
        scale = max(float(np.max(np.abs(ref[:,1]))),1e-12)
        if np.max(np.abs(delta))/scale > 1e-5:
            raise SystemExit('FAIL: spectrum differs from reference')
        print('PASS: spectra agree within relative tolerance 1e-5')


if __name__ == '__main__':
    main()
