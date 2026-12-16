"""Offline release checks. No external files required."""
from pathlib import Path
import hashlib,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Checksum mismatch: '+name)
    ix=pd.read_csv(ROOT/'data/index.csv')
    assert len(ix)==121 and ix.dataset.nunique()==25
    for r in ix.itertuples():
        with np.load(ROOT/'data/observations'/r.dataset/(r.condition+'.npz'),allow_pickle=False) as z:
            assert set(z.files)=={'time_s','omega1_obs_rad_s','omega5_obs_rad_s','Tg_lss_Nm'}
            for k in z.files:
                assert z[k].shape==(2401,) and np.isfinite(z[k]).all()
            np.testing.assert_allclose(z['time_s'],np.arange(2401)*.05,atol=1e-8)
    a=ROOT/'results/replay'
    d=pd.read_csv(a/'reference_scores.csv').groupby('noise')
    assert list(d.size())==[16,47,47]
    np.testing.assert_allclose(d.E_Ta.mean(),[4.422781,4.245703,5.505326],atol=1e-5)
    assert len(pd.read_csv(ROOT/'results/parameter_grid/stage1_metrics.csv'))==99
    for tag,folder,solver in [('reference','C1.0_J1.0','local'),('offset','C0.9_J1.05','horizons')]:
        cols=['dataset','method']
        def prepare(f):
            return pd.read_csv(f).set_index(cols).sort_index()
        ref=prepare(a/(tag+'.csv'))
        if '--rerun' in sys.argv:
            cur=prepare(ROOT/'runs'/folder/'clean/both'/solver/'all/metrics.csv')
            assert cur.index.equals(ref.index)
            np.testing.assert_allclose(cur[['E_K','E_Ta','shaft1']],ref[['E_K','E_Ta','shaft1']],atol=1e-3,rtol=1e-5)
    print('Checks passed.')
if __name__=='__main__': main()
