"""Unit tests for the dielectric formulas and backwards-compatible inputs."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model_screening import (BOHR_ANG, epsilon_3d, read_config,
                             screening_values, vasp_mbse_screening, write_fragment)


class TestVaspMBSE(unittest.TestCase):
    def config(self, settings):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'screening.toml'
            path.write_text('[screening]\noutput="MODEL"\nngvectors=59\n'
                            'kappa=12.0\nxc_label="PBE"\n' + settings)
            return read_config(path)

    def test_gaussian_reference_and_units(self):
        kappa = 1/0.083
        lam = 1.22
        q = np.array([0., .1, .5, 1., 2., 10.])  # bohr^-1
        eps, x = vasp_mbse_screening(q, kappa, lam)
        expected = -(1 - .083)*np.exp(-(q/BOHR_ANG)**2/(4*lam**2))
        np.testing.assert_allclose(x, expected, rtol=2e-14, atol=0)
        np.testing.assert_allclose(1/eps, 1+expected, rtol=2e-14, atol=0)
        self.assertAlmostEqual(eps[0], kappa, places=13)
        self.assertEqual(eps[-1], 1.)
        self.assertTrue(np.all(np.diff(eps) <= 0))
        _, x_at_scale = vasp_mbse_screening(2*lam*BOHR_ANG, kappa, lam)
        self.assertAlmostEqual(float(x_at_scale), -(1-.083)/np.e)

    def test_bare_limit(self):
        eps, x = vasp_mbse_screening(np.array([0., 1., 80.]), 1., 1.22)
        np.testing.assert_array_equal(eps, 1.)
        np.testing.assert_array_equal(x, 0.)

    def test_config_dispatch(self):
        c = self.config('model="vasp_mbse"\nlambda_ang_inv=1.22\n')
        eps, x = screening_values(np.array([0., 1.]), c)
        reference = vasp_mbse_screening(np.array([0., 1.]), 12., 1.22)
        np.testing.assert_array_equal(eps, reference[0])
        np.testing.assert_array_equal(x, reference[1])
        self.assertNotIn('alpha', c)
        self.assertNotIn('density_ang3', c)

    def test_invalid_config(self):
        for config in ('model="vasp_mbse"\n',
                       'model="vasp_mbse"\nlambda_ang_inv=0\n',
                       'model="vasp_mbse"\nlambda_ang_inv=-1\n',
                       'model="vasp_mbse"\nlambda_ang_inv=inf\n',
                       'model="vasp_mbse"\nlambda_ang_inv=true\n',
                       'model="vasp_mbse"\nlambda_ang_inv=1\nalpha=1.5\n',
                       'model="vasp_mbse"\nlambda_ang_inv=1\ndensity_ang3=0.2\n',
                       'model="vasp_mbse"\nlambda_ang_inv=1\nconstant=true\n',
                       'lambda_ang_inv=1\ndensity_ang3=0.2\n',
                       'model="wrong"\n'):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.config(config)

    @unittest.skipUnless(importlib.util.find_spec('netCDF4'), 'netCDF4 unavailable')
    def test_yambo_fragment(self):
        from netCDF4 import Dataset
        _, x = vasp_mbse_screening(np.array([0., .1, 1., 5.]), 12., 1.22)
        diagonal = x.astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ndb.em1s_fragment_1'
            write_fragment(path, 1, diagonal, 0, Dataset)
            with Dataset(str(path)) as db:
                db.set_auto_maskandscale(False)
                matrix = np.asarray(db['X_Q_1'][:])
            self.assertEqual(matrix.shape, (1, 4, 4, 2))
            np.testing.assert_array_equal(matrix[0, :, :, 0], np.diag(diagonal))
            np.testing.assert_array_equal(matrix[0, :, :, 1], 0.)

    def test_legacy_fixture_unchanged(self):
        c = self.config('density_ang3=0.2\n')
        self.assertEqual(c['model'], 'cappellini')
        self.assertEqual(c['alpha'], 1.5)
        reference = np.loadtxt(Path(__file__).parent / 'MODEL_DIRECT' / 'model_head.dat')
        c['kappa'] = 11.3
        eps, x = screening_values(reference[:, 1], c)
        np.testing.assert_allclose(eps, reference[:, 2], rtol=2e-14, atol=0)
        np.testing.assert_array_equal(x.astype(np.float32), reference[:, 3].astype(np.float32))
        np.testing.assert_array_equal(eps, epsilon_3d(reference[:, 1], 11.3, .2))
        constant = self.config('constant=true\n')
        eps, x = screening_values(np.array([0., 1., 2.]), constant)
        np.testing.assert_array_equal(eps, 12.)
        np.testing.assert_array_equal(x, 1/12.-1.)


if __name__ == '__main__':
    unittest.main()
