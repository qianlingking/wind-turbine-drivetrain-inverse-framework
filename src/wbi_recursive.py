"""Described reproduction/adaptation of Valikhani et al. (2023), Eq.18--19.

Shared known J/C and K=alpha*K0 replace the original uncertain inertia/LSS
stiffness. Exact FOH replaces Newmark. No true-state initial values are used.
Repeated covariance updates and constant Q follow the described paper, not an
ordinary iterated-EKF fixed-prior MAP. Outputs are not calibrated confidence CIs.
"""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import expm_frechet
sys.path.insert(0,str(Path(__file__).resolve().parent))
from baseline_config import J,K0,C,DATA,OUT,digest

def response(phi,state,tg,dt):
    alpha=np.exp(phi[0]);a=np.zeros((9,9));da=np.zeros((9,9))
    a[:4,4:]=np.column_stack([np.eye(4),np.zeros(4)])-np.column_stack([np.zeros(4),np.eye(4)])
    for i in range(4):
        a[4+i,i]-=alpha*K0[i]/J[i];a[5+i,i]+=alpha*K0[i]/J[i+1]
        da[4+i,i]-=alpha*K0[i]/J[i];da[5+i,i]+=alpha*K0[i]/J[i+1]
        a[4+i,4+i]-=C[i]/J[i];a[4+i,5+i]+=C[i]/J[i]
        a[5+i,4+i]+=C[i]/J[i+1];a[5+i,5+i]-=C[i]/J[i+1]
    b=np.zeros((9,2));b[4,0]=1/J[0];b[8,1]=-1/J[-1]
    aug=np.zeros((13,13));direction=np.zeros_like(aug)
    aug[:9,:9]=a;aug[:9,9:11]=b;aug[9:11,11:]=np.eye(2);direction[:9,:9]=da
    e,de=expm_frechet(aug*dt,direction*dt)
    z=state.copy();sens=np.zeros((9,11));ys=[];hs=[];zs=[]
    for i in range(10):
        ys.extend(z[[4,8]]);hs.extend(sens[[4,8]]);zs.append(z.copy())
        if i==9:break
        u=np.array([phi[i+1]*1e6,tg[i]]);du=np.array([(phi[i+2]-phi[i+1])*1e6/dt,(tg[i+1]-tg[i])/dt])
        ns=e[:9,:9]@sens;ns[:,0]+=de[:9,:9]@z+de[:9,9:11]@u+de[:9,11:]@du
        ns[:,i+1]+=e[:9,9]*1e6-e[:9,11]*1e6/dt;ns[:,i+2]+=e[:9,11]*1e6/dt
        z=e[:9,:9]@z+e[:9,9:11]@u+e[:9,11:]@du;sens=ns
    return np.array(ys),np.array(hs),np.array(zs)

def fit_visible(d,alpha0):
    if any('true' in c.lower() for c in d.columns):raise ValueError('Truth not permitted')
    t=d.time_s.to_numpy();obs=d[['omega1_obs_rad_s','omega5_obs_rad_s']].to_numpy();tg=d.Tg_lss_Nm.to_numpy();dt=float(np.median(np.diff(t)))
    state=np.r_[tg[0]/(alpha0*K0),np.linspace(obs[0,0],obs[0,1],5)]
    phi=np.r_[np.log(alpha0),np.full(10,5.)];cov=np.diag(np.r_[.8**2,np.full(10,100.)]);q=np.diag(np.r_[.001**2,np.full(10,.01**2)])
    r=np.diag(np.tile((_measurement_noise_fraction*np.sqrt(np.mean(obs**2,axis=0)))**2,10));history=[]
    states=np.zeros((len(t),9));ta=np.zeros(len(t));counts=np.zeros(len(t));alphas=np.zeros(len(t))
    for start in range(0,len(t)-9,5):
        y=obs[start:start+10].reshape(-1);previous=np.inf;patience=0
        for it in range(1,101):
            yp,h,z=response(phi,state,tg[start:start+10],dt);prior=cov+q
            gain=np.linalg.solve(h@prior@h.T+r,h@prior).T
            new=phi+gain@(y-yp)
            raw_new=new.copy();step=1.;backtracks=0;projected=False
            if not np.isfinite(raw_new).all():
                _event_sink(dict(start_sample=start,iteration=it,event='nonfinite_rejected',raw_log_alpha=float(raw_new[0]),step=0.,backtracks=0,projected=False))
                # A nonfinite direction cannot be recovered by clipping.
                # Reject it without changing phi/cov; record explicit failure.
                raise FloatingPointError(f'nonfinite update rejected at sample {start}')
            while not -3<new[0]<3 and backtracks<12:
                step*=.5;backtracks+=1;new=phi+step*(raw_new-phi)
            if not -3<new[0]<3:
                new[0]=np.clip(new[0],np.nextafter(-3.,0.),np.nextafter(3.,0.));projected=True
            if backtracks or projected:
                _event_sink(dict(start_sample=start,iteration=it,event='boundary_guard',raw_log_alpha=float(raw_new[0]),step=step,backtracks=backtracks,projected=projected))
            # Joseph covariance uses the accepted effective gain, not full gain.
            gain=step*gain
            ik=np.eye(11)-gain@h;cov=ik@prior@ik.T+gain@r@gain.T;cov=(cov+cov.T)/2
            if np.linalg.eigvalsh(cov).min()<-1e-8:raise FloatingPointError('Bayes covariance not PSD')
            change=np.linalg.norm(new-phi)/max(np.linalg.norm(phi),1.);objective=float((y-yp)@np.linalg.solve(r,y-yp))
            stable=step==1. and not projected and change<1e-4 and abs(previous-objective)/max(1,previous if np.isfinite(previous) else 1)<1e-5
            patience=patience+1 if stable else 0;phi=new;previous=objective
            if patience>=5:break
        yp,h,z=response(phi,state,tg[start:start+10],dt)
        sl=slice(start,start+10);states[sl]+=z;ta[sl]+=phi[1:]*1e6;alphas[sl]+=np.exp(phi[0]);counts[sl]+=1
        history.append(dict(start_sample=start,start_s=t[start],iterations=it,converged=patience>=5,alpha=np.exp(phi[0]),objective=previous,minimum_covariance_eigenvalue=float(np.linalg.eigvalsh(cov).min())))
        _history_sink(history[-1])
        state=z[5].copy();keep=np.r_[0,np.arange(6,11)];nextcov=np.zeros_like(cov);nextcov[:6,:6]=cov[np.ix_(keep,keep)];nextcov[6:,6:]=np.eye(5)*100
        phi=np.r_[phi[keep],np.full(5,5.)];cov=nextcov
    covered=counts>0
    states[covered]/=counts[covered,None];ta[covered]/=counts[covered];alphas[covered]/=counts[covered]
    for j in range(9):states[:,j]=np.interp(t,t[covered],states[covered,j])
    ta=np.interp(t,t[covered],ta[covered]);alphas=np.interp(t,t[covered],alphas[covered])
    omega=states[:,4:];v=omega[:,:-1]-omega[:,1:];tc=states[:,:4]*(alphas[:,None]*K0)+v*C
    return dict(omega=omega,v=v,delta=states[:,:4],Ta=ta,T_bal=tc.copy(),T_con=tc),history,float(np.exp(phi[0]))

