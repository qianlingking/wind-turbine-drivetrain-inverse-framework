"""Replay the released observations. Scores are computed only after fitting."""
import argparse, os, json
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from stage1_endpoint_iwjp import identify
from stage2_five_mass_sppsi import reconstruct
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
SPEED=['omega1_obs_rad_s','omega5_obs_rad_s']

def read_obs(ds,condition):
    with np.load(DATA/'observations'/ds/(condition+'.npz'),allow_pickle=False) as z:
        return pd.DataFrame(dict(z))

def target(ds):
    if 'D80' in ds: return .8
    if 'D90' in ds: return .9
    return float(ds[3:]) if ds.startswith('MS-') else 1.

def score(ds,t,p):
    def rel(x,y):
        x,y=np.asarray(x)[:2400],np.asarray(y)[:2400]
        if x.shape!=y.shape or not np.isfinite(x).all(): raise ValueError(ds)
        return 100*np.linalg.norm(x-y)/np.linalg.norm(y)
    def aligned(name):
        df=pd.read_csv(DATA/'scoring'/ds/name)
        idx=pd.Index(df.iloc[:,0]).get_indexer(np.asarray(t)[:2400],method='nearest',tolerance=1e-8)
        assert len(set(idx))==2400 and min(idx)>=0
        return df.iloc[idx]
    v=aligned('reference.csv')
    s=dict(E_Ta=rel(p['Ta'],v.Ta))
    if 'Ts' in p:
        s['shaft1']=rel(p['Ts'][:,0],v.Ts1)
        if ds.startswith('OF-'):
            aux=aligned('auxiliary.csv')
            s['D234_aux']=rel(p['Ts'][:,1:],aux[[f'Ts{i}_mean_Nm' for i in range(2,5)]])
        else:
            for k,n in [('Ts',4),('omega',5),('delta',4)]:
                s['E_'+k]=rel(p[k],v[[k+str(i+1) for i in range(n)]])
    return s

def run(a):
    ix=pd.read_csv(DATA/'index.csv')
    ix=ix[ix.condition==a.condition]
    if a.group!='all': ix=ix[ix.structural_group==a.group]
    if ix.empty: raise ValueError('Check group/condition in data/index.csv')
    noise=0 if a.condition=='clean' else int(a.condition[5])/100
    c,j=(.9,1.05) if a.offset else a.factors
    if c<=0 or j<=0: raise ValueError('Positive factors required')
    out=ROOT/'runs'/f'C{c}_J{j}'/a.condition/a.channel/a.solver/a.group
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for group,frame in ix.groupby('structural_group'):
        obs={}
        sig={}
        for ds in frame.dataset:
            par=json.loads((ROOT/'parameters'/(ds+'.json')).read_text())
            if obs: assert par==previous
            previous=par
            obs[ds]=read_obs(ds,a.condition)
            clean=read_obs(ds,'clean')
            sig[ds]=noise*np.sqrt((clean[SPEED]**2).mean()).mean() if noise else np.sqrt(1e-7)
            if a.channel!='both':
                k=SPEED[int(a.channel=='rotor')]
                obs[ds][k]=clean[k]
        J,C,K=[np.array(par[x],float) for x in ('baseline_J','baseline_C','K0')]
        J[-1]*=j
        C*=c
        keq=1/sum(1/K)
        loc=out/group
        fit=identify(obs,J[-1],sum(C/K**2)*keq**2,keq,loc)
        alpha=fit['alpha_hat']
        print(group,fit['status'],alpha,flush=True)
        for ds,d in obs.items():
            row=dict(dataset=ds,group=group,status=fit['status'],alpha=alpha)
            if fit['status']!='OK':
                rows.append(row)
                continue
            row['E_K']=100*abs(alpha/target(ds)-1)
            if a.channel!='both' or a.solver=='structure':
                rows.append(row)
                continue
            folder=loc/ds
            folder.mkdir(exist_ok=True)
            if a.solver=='local':
                pred,carry,_,_=reconstruct(d,J,alpha*K,C,sig[ds],1.)
                pd.DataFrame(carry).to_csv(folder/'posterior_carry.csv',index=False)
                outputs={'local':pred}
            elif a.solver=='horizons':
                from horizons import compare
                outputs=compare(d,alpha*K,dict(J=J,C=C,sigma=sig[ds],q_scale=1.))
            else:
                import importlib
                m=importlib.import_module(a.solver)
                m.J,m.C,m.K0=J,C,K
                m._measurement_noise_fraction=max(.01,noise)
                events,history=[],[]
                m._event_sink,m._history_sink=events.append,history.append
                pred,h,end=m.fit_visible(d,alpha)
                pd.DataFrame(h).to_csv(folder/'history.csv',index=False)
                pd.DataFrame(events).to_csv(folder/'guards.csv',index=False)
                row.update(terminal_alpha=end,terminal_E_K=100*abs(end/target(ds)-1))
                outputs={a.solver:pred}
            for method,p in outputs.items():
                np.savez_compressed(folder/(method+'.npz'),time=d.time_s.to_numpy(),**p)
                rows.append(dict(row,method=method,**score(ds,d.time_s,p)))
    df=pd.DataFrame(rows)
    df.to_csv(out/'metrics.csv',index=False)
    print(out)
    u=df[df.dataset!='MS-1.0']
    print('Stiffness by group (%):',u.groupby('group').E_K.first().to_dict() if 'E_K' in u else 'no estimates')
    print(u.drop(columns=['alpha','E_K'],errors='ignore').groupby([u.dataset.str.startswith('OF-').rename('native')]+(['method'] if 'method' in u else [])).mean(numeric_only=True).to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',default='MC-G')
    p.add_argument('--condition',default='clean')
    p.add_argument('--channel',choices=['both','rotor','generator'],default='both')
    p.add_argument('--solver',choices=['structure','local','horizons','wbi_recursive','wbi_fixed'],default='local')
    select=p.add_mutually_exclusive_group()
    select.add_argument('--offset',action='store_true')
    select.add_argument('--factors',nargs=2,type=float,default=(1.,1.))
    run(p.parse_args())
