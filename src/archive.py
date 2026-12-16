"""Validate and optionally replay the archived Stage-II inputs directly from a ZIP."""
from reproduce import *
import zipfile,io

def load(z,n):
    with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as f:
        return dict(f)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--replay',help='offset experiment_id, first or all')
    a=parser.parse_args()
    base=ROOT/'results'
    cases=pd.read_csv(base/'offset/all_cases.csv')
    ids=cases.experiment_id.unique()
    out=ROOT/'runs/archive'
    out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(a.archive) as z:
        records=[]
        for r in pd.read_csv(base/'reference/reference_load_verified.csv').itertuples():
            if r.status!='VERIFIED': continue
            p=load(z,f'reference/{r.dataset}/noise{r.noise}_seed{r.seed}/prediction.npz')
            sc=score(r.dataset,p['time'],p)
            np.testing.assert_allclose([sc['E_Ta'],sc['shaft1'],sc['D234_aux']],[r.E_Ta_pct,r.E_Ts1_native_pct,r.E_Ts234_pseudo_pct],atol=1e-6)
            records.append(dict(dataset=r.dataset,noise=r.noise,seed=r.seed,**sc))
        pd.DataFrame(records).to_csv(out/'reference_scores.csv',index=False)
        print('Native reference scores checked:',len(records))
        chosen=ids[0] if a.replay=='first' else a.replay
        if chosen and chosen!='all' and chosen not in ids: raise ValueError(chosen)
        rows=[]
        for uid in ids:
            prefix='offset/'+uid+'/'
            cfg=json.loads(z.read(prefix+'configuration.json'))
            p=load(z,prefix+'prediction.npz')
            if chosen in ('all',uid):
                obs=pd.read_csv(io.BytesIO(z.read(prefix+'observations.csv')))
                pred,*_=reconstruct(obs,cfg['J'],cfg['K'],cfg['C'],cfg['sigma'],cfg['q_scale'])
                for k,v in pred.items():
                    np.testing.assert_allclose(v,p[k],rtol=1e-5,atol=1e-6)
                print('Replay OK',uid)
            if len(p['time'])==2401 and np.allclose(p['time'],np.arange(2401)/20):
                rows.append(dict(experiment_id=uid,**score(cfg['dataset'],p['time'],p)))
        pd.DataFrame(rows).to_csv(out/'offset_20Hz.csv',index=False)
        print('Offset configurations:',len(ids),'aligned 20 Hz:',len(rows))

if __name__=='__main__': main()
