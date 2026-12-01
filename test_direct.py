"""Synthetic, RPA-free schema and numerical regression tests. Run with netCDF4."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import generate_model_screening_direct as m

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None


class ModelTests(unittest.TestCase):
    def test_formula(self):
        Q = np.linspace(0, 10, 100)
        n = .20*m.BOHR_ANG**3
        kf = (3*np.pi**2*n)**(1/3)
        expected = 1+1/(1/(11.3-1)+1.5*Q**2/(4*kf/np.pi)+Q**4/(4*(4*np.pi*n)))
        np.testing.assert_allclose(m.epsilon_3d(Q,11.3,.20),expected,rtol=1e-14)
        np.testing.assert_array_equal(m.epsilon_3d(Q,11.3,None,constant=True),np.full(100,11.3))
        self.assertAlmostEqual(m.epsilon_3d(Q,11.3,.20)[0],11.3)

    def test_config(self):
        c = m.read_config(Path(__file__).with_name('silicon_direct.toml'))
        self.assertEqual(c['ngvectors'],59)
        self.assertTrue(c['save'].is_absolute())
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'bad.toml'
            p.write_text('[screening]\noutput="x"\nngvectors=0\nkappa=11.3\nxc_label="PBE"\n')
            with self.assertRaises(ValueError):
                m.read_config(p)

    @unittest.skipIf(Dataset is None,'netCDF4 Python package unavailable')
    def test_save_and_database(self):
        with tempfile.TemporaryDirectory() as t:
            save = Path(t)/'SAVE'
            save.mkdir()
            dim = np.zeros(18)
            dim[:8] = [12345,5,3,0,23927,16,2,7]
            dim[11:13] = 1
            g = np.array([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],dtype='f4')
            q = np.array([[0,0,0],[.5,0,0]],dtype='f4')
            with Dataset(str(save/'ns.db1'),'w',format='NETCDF4_CLASSIC') as db:
                for name,val in {'DIMENSIONS':dim,'LATTICE_PARAMETER':[10,10,10], 'G-VECTORS':g.T,'WF_G_COMPONENTS':[7]}.items():
                    m.put(db,name,val)
            with Dataset(str(save/'ndb.kindx'),'w',format='NETCDF4_CLASSIC') as db:
                for name,val in {'HEAD_VERSION':[5,3,0],'HEAD_REVISION':[23927],'SERIAL_NUMBER':[12345],'SPIN_VARS':[1,1],
                                 'nXkibz':[2],'nXkbz':[2],'q_nibz':[2],'q_nbz':[2],'Xk_grid_is_uniform':[1],'Qpts':q.T}.items():
                    m.put(db,name,val)
            geom = m.read_save(save,7,Dataset)
            with self.assertRaisesRegex(ValueError,'splits a G shell'):
                m.read_save(save,3,Dataset)
            root = Path(t)
            m.write_header(root/'ndb.em1s',{'xc_label':'PBE'},geom,Dataset)
            with Dataset(str(root/'ndb.em1s')) as db:
                np.testing.assert_array_equal(db['HEAD_QPT'][:],q.T)
                np.testing.assert_array_equal(db['X_RL_vecs'][:],g.T)
                np.testing.assert_array_equal(db['HEAD_R_LATT'][:],[2,2,2,2])
                self.assertEqual(db['X_PARS_1'][0],7)
                self.assertEqual(db['CUTOFF'][:].tobytes().decode().strip(),'none')
            for i,qi in enumerate(q,1):
                Q = np.linalg.norm(2*np.pi*(g+qi)/10,axis=1)
                diag = (1/m.epsilon_3d(Q,11.3,.20)-1).astype('f4')
                for compression in (0,1):
                    f = root/f'ndb.em1s_fragment_{i}_{compression}'
                    m.write_fragment(f,i,diag,compression,Dataset)
                    with Dataset(str(f)) as db:
                        X = db[f'X_Q_{i}'][0]
                        np.testing.assert_array_equal(X[:,:,0],np.diag(diag))
                        np.testing.assert_array_equal(X[:,:,1],np.zeros((7,7)))
                        self.assertEqual(db[f'FREQ_PARS_sec_iq{i}'][5],1)


if __name__ == '__main__':
    unittest.main()
