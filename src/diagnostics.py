from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time,hashlib,argparse
import numpy as np,pandas as pd
from scipy.linalg import svd,expm
from scipy.optimize import least_squares
from concurrent.futures import ProcessPoolExecutor,as_completed
import stage1_endpoint_iwjp as model
from reproduce import ROOT,read_obs
B=ROOT
R=ROOT/'runs'/'diagnostics'
REF=ROOT/'runs'/'C1.0_J1.0'/'clean'/'both'/'local'/'all'
R.mkdir(parents=True,exist_ok=True)
def dump(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
def par(ds):
 p=json.loads((B/'parameters'/(ds+'.json')).read_text());K=np.array(p['K0']);C=np.array(p['baseline_C']);return float(p['baseline_J'][-1]),float(np.sum(C/K**2)/np.sum(1/K)**2),float(1/np.sum(1/K))
def obs(ds): return read_obs(ds,"clean")
def truth(ds):return .8 if 'D80' in ds else .9 if 'D90' in ds else float(ds[3:]) if ds.startswith('MS-') else 1.
def windows(data):
 return tuple(np.array([d[(d.time_s>=12*w)&(d.time_s<12*(w+1))][name].to_numpy() for d in data.values() for w in range(10)]) for name in ['omega1_obs_rad_s','omega5_obs_rad_s','Tg_lss_Nm'])
def align(U,V):
 a,_,b=svd(V.T@U,full_matrices=False);return V@a@b
def sensitivity(data,alpha,J,C,K):
 X,Y,T=windows(data);U,F,G=model.transfer(alpha,K,C,J);mu=X@F.T+T@G.T;coef=(Y-mu)@U;res=Y-mu-coef@U.T;cols=[];h=1e-4
 for axis in ['K','J']:
  pert=[]
  for sign in [1,-1]:
   a=alpha*np.exp(sign*h) if axis=='K' else alpha;j=J*np.exp(sign*h) if axis=='J' else J
   u,f,g=model.transfer(a,K,C,j);u=align(U,u);pert.append(X@f.T+T@g.T+coef@u.T)
  s=(pert[0]-pert[1])/(2*h);s-=s@U@U.T;cols.append(s)
 return np.stack(cols,axis=-1),res
def reference_checks():
 rows=[];bounds=[];sens=[]
 for group in [p.name for p in REF.iterdir() if p.is_dir() and p.name!='MS-1.0']:
  out=REF/group;v=json.loads((out/'result.json').read_text());w=pd.read_csv(out/'window_profiles.csv');ok=w.eligible.astype(bool)&w.information.gt(0);weights=w.loc[ok,'information'].to_numpy();weights/=weights.sum();aa=w.loc[ok,'alpha_local'].to_numpy()
  estimates={'IWJP':v['alpha_hat'],'arithmetic_all_windows':w.alpha_local.mean(),'WP-IWP':float(np.exp(weights@np.log(aa)))}
  for method,a in estimates.items():rows.append(dict(group=group,method=method,alpha=a,E_K_pct=100*abs(a/truth(group)-1),total_windows=len(w),eligible_windows=int(ok.sum()),provenance=str(out)))
  datasets=w.dataset.drop_duplicates().tolist();data={ds:obs(ds) for ds in datasets};J,C,K=par(datasets[0]);S,res=sensitivity(data,v['alpha_hat'],J,C,K);ns=np.sum(S[:,:,0]**2,axis=1);N=S.shape[1];info=w.information.to_numpy();active=ok.to_numpy();ww=w.joint_weight.to_numpy();rawsum=float(N*info[active].sum());gnsum=float(ns[active].sum())
  unit=float(1/np.sqrt(gnsum));weighted=float(np.sqrt(np.sum((ww/N)**2*ns))/(np.sum(ww/N*ns)));rawunit=float(np.sqrt(2/rawsum))
  rms=np.mean([np.sqrt(np.mean(d.omega5_obs_rad_s**2)) for d in data.values()]);bounds.append(dict(group=group,eligible=int(ok.sum()),N=N,sum_N_I_raw=rawsum,Gaussian_GN_information_per_sigma_squared=gnsum,CR_sd_logalpha_per_sigma=unit,raw_curvature_sd_per_sigma=rawunit,weighted_sd_per_sigma=weighted,weighted_to_CR_ratio=weighted/unit,sigma_for_1pct_sd_GN=.01/unit,sigma_for_1pct_sd_raw=.01/rawunit,speed_RMS=rms,noise_percent_RMS_for_1pct_sd=100*.01/unit/rms))
  flat=S.reshape(-1,2);norm=np.linalg.norm(flat,axis=0);u=flat/norm;sv=np.linalg.svd(u,compute_uv=False);rho=float(u[:,0]@u[:,1]);sens.append(dict(group=group,correlation_K_J=rho,normalized_singular_ratio=sv[-1]/sv[0],local_K_uncertainty_inflation_if_J_unknown=float(1/np.sqrt(max(1-rho*rho,1e-30))),projected_sensitivity_rank=int(np.linalg.matrix_rank(u))))
 pd.DataFrame(rows).to_csv(R/'reference_aggregation.csv',index=False);pd.DataFrame(bounds).to_csv(R/'noise_information_bounds.csv',index=False);pd.DataFrame(sens).to_csv(R/'identifiability_sensitivity.csv',index=False)
 # Regresor-rank counterexample to an unconditional K/J-only claim.
 dt=.05;t=np.arange(2401)*dt;wr=1+.01*np.sin(2*np.pi*.7*t)+.006*np.sin(2*np.pi*1.9*t);tg=3e6+4e5*np.sin(2*np.pi*.3*t)+2e5*np.cos(2*np.pi*1.3*t);J,C,K=par('OF-01');M=np.array([[0,-1],[K/J,-C/J]]);U=np.array([[1,0],[C/J,-1/J]]);aug=np.zeros((6,6));aug[:2,:2]=M;aug[:2,2:4]=U;aug[2:4,4:]=np.eye(2);E=expm(aug*dt);P=E[:2,2:4]-E[:2,4:]/dt;Q=E[:2,4:]/dt;z=np.zeros((len(t),2));z[0]=[tg[0]/K,wr[0]]
 for i in range(1,len(t)):z[i]=E[:2,:2]@z[i-1]+P@np.array([wr[i-1],tg[i-1]])+Q@np.array([wr[i],tg[i]])
 acc=K/J*z[:,0]+C/J*(wr-z[:,1])-tg/J;design=np.column_stack([z[:,0]-z[0,0],wr-z[:,1],-acc,np.ones(len(t))]);norm=np.linalg.norm(design,axis=0);D=design/norm;fit=np.linalg.lstsq(D,tg,rcond=None)[0]/norm;sv=np.linalg.svd(D,compute_uv=False)
 dump(R/'structural_counterexample.json',dict(purpose='algebraic identifiability diagnostic, not independent physical validation',known_dynamic_torque=True,unknown_initial_twist=True,regression_rank=int(np.linalg.matrix_rank(D)),singular_values=sv.tolist(),relative_K_error=abs(fit[0]/K-1),relative_C_error=abs(fit[1]/C-1),relative_J_error=abs(fit[2]/J-1)))
 # Identifiability diagnostics using two actual records, after profiling local states.
 ident=[]
 for ds in ['OF-01','MC-MS']:
  data={ds:obs(ds)};J,C,K=par(ds);X,Y,T=windows(data)
  def residual(p):
   u,f,g=model.transfer(np.exp(p[0]),K,C,J*np.exp(p[1]));r=Y-X@f.T-T@g.T;r-=r@u@u.T;return r.ravel()
  fit=least_squares(residual,[0.,0.],bounds=(np.log([.2,.7]),np.log([3,1.3])),diff_step=1e-4,ftol=1e-11,xtol=1e-11,gtol=1e-12,max_nfev=100)
  ident.append(dict(dataset=ds,alpha_fit=float(np.exp(fit.x[0])),J_multiplier_fit=float(np.exp(fit.x[1])),cost=fit.cost,status=fit.status,kind='diagnostic joint profile, not replacement Stage I'))
 pd.DataFrame(ident).to_csv(R/'joint_profile_diagnostic.csv',index=False)
 return bounds

def mc_task(task):
 scale,seed=task;ds='OF-01';out=R/'MC'/f'scale{scale:g}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
 if (out/'metrics.json').exists():return json.loads((out/'metrics.json').read_text())
 data=obs(ds);J,C,K=par(ds);alpha=json.loads((REF/'nominal14/result.json').read_text())['alpha_hat'];X,Y,T=windows({ds:data});U,F,G=model.transfer(alpha,K,C,J);mu=X@F.T+T@G.T;coef=(Y-mu)@U;pred=mu+coef@U.T;S,_=sensitivity({ds:data},alpha,J,C,K);norms=np.sum(S[:,:,0]**2,axis=1);weights=norms/norms.sum();sigma_star=.01*np.sqrt(norms.sum());sigma=sigma_star*scale
 d=data.copy();d.loc[:2399,'omega5_obs_rad_s']=pred.ravel()+np.random.default_rng(seed).normal(size=2400)*sigma
 result=model.identify({ds:d},J,C,K,out)
 xx,yy,tt=windows({ds:d});mat=np.load(out/'actual_profiles.npz');values=weights@mat['objectives']
 def f(a):
  u,ff,gg=model.transfer(a,K,C,J);r=yy-xx@ff.T-tt@gg.T;r-=r@u@u.T;return float(weights@np.mean(r*r,axis=1))
 _,fixed,ok=model.optimize(f,model.GRID,values);weighted_factor=np.sqrt(np.sum(weights**2*norms))/(weights@norms)
 row=dict(scale=scale,seed=seed,sigma=sigma,alpha_true=alpha,alpha_IWJP=result['alpha_hat'],alpha_frozen_weights=fixed,IWJP_status=result['status'],at_boundary=result['at_boundary'],eligible=result['eligible_windows'],predicted_CR_sd_logalpha=sigma/np.sqrt(norms.sum()),predicted_frozen_sd_logalpha=sigma*weighted_factor,calibration='two-mass model-consistent surrogate conditioned on observed rotor/Tg; numerical uncertainty check only')
 dump(out/'metrics.json',row);return row


if __name__=='__main__':
 if not (REF/'metrics.csv').exists(): sys.exit('Run python src/reproduce.py --group all first.')
 reference_checks()
 if '--mc' in sys.argv:
  for row in pd.read_csv(ROOT/'results/reference/MC_metrics.csv').itertuples():
   mc_task((row.scale,row.seed))
 print(R)
