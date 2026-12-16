"""Endpoint two-state variable projection and information-weighted joint Profile.
No reference load/state is accepted. Save estimates before any scoring.
"""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np,pandas as pd
from scipy.linalg import expm,svd,toeplitz
from scipy.optimize import minimize_scalar
GRID=np.geomspace(.2,3.,101)
def transfer(a,Kref,Ceq,Jg,n=240,dt=.05):
 A=np.array([[0.,-1.],[a*Kref/Jg,-Ceq/Jg]]);B=np.array([[1.,0.],[Ceq/Jg,-1/Jg]]);aug=np.zeros((6,6));aug[:2,:2]=A;aug[:2,2:4]=B;aug[2:4,4:]=np.eye(2);E=expm(aug*dt);Ad=E[:2,:2];P=E[:2,2:4]-E[:2,4:]/dt;Q=E[:2,4:]/dt
 eigen,V=np.linalg.eig(Ad);phi=np.einsum('ik,nk,kj->nij',V,eigen[None,:]**np.arange(n)[:,None],np.linalg.inv(V)).real;D=phi[:,1,:];D=D/np.linalg.norm(D,axis=0);U,S,_=svd(D,full_matrices=False)
 h=np.zeros((n,2));h[0]=Q[1];h[1:]=phi[1:,1,:]@Q+phi[:-1,1,:]@P;T=[]
 for k in range(2):
  M=toeplitz(h[:,k],np.r_[h[0,k],np.zeros(n-1)]);M[0,0]=0;M[1:,0]=phi[:-1,1,:]@P[:,k];T.append(M)
 return U,*T

def optimize(fun,grid,values):
 candidates=[(values[0],grid[0],True),(values[-1],grid[-1],True)]
 for i in range(1,len(grid)-1):
  if values[i]<=values[i-1] and values[i]<=values[i+1]:
   o=minimize_scalar(fun,bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-9,'maxiter':200});candidates.append((o.fun,o.x,bool(o.success)))
 return min(candidates)


def read_observation(path):
 path=Path(path)
 if path.suffix=='.npz':
  z=np.load(path);return pd.DataFrame({k:z[k] for k in z.files})
 return pd.read_csv(path)

def identify(observations,Jg,Ceq,Kref,output=None,weighting='IWJP'):
 start=time.perf_counter();windows=[];meta=[];dt=None
 for dataset,obs in observations.items():
  if any('true' in k.lower() or 'reference' in k.lower() for k in obs.columns):raise ValueError('Only observable input columns are accepted')
  t=obs.time_s.to_numpy();delta=float(np.median(np.diff(t)))
  if dt is None:dt=delta
  if not np.isclose(dt,delta):raise ValueError('Joint records must share a sampling grid')
  if not np.allclose(np.diff(t),delta,atol=1e-9):raise ValueError('Nonuniform time grid')
  nw=int(round((t[-1]-t[0])/12))
  if nw<1 or not np.isclose(nw*12,t[-1]-t[0],atol=delta):raise ValueError('Require complete 12-s windows')
  for wi in range(nw):
   b=obs[(obs.time_s>=t[0]+wi*12)&(obs.time_s<t[0]+(wi+1)*12)];windows.append(b);meta.append({'dataset':dataset,'window_id':wi+1})
 X=np.array([w.omega1_obs_rad_s for w in windows]);Y=np.array([w.omega5_obs_rad_s for w in windows]);T=np.array([w.Tg_lss_Nm for w in windows]);n=len(windows)
 if not all(np.isfinite(v).all() for v in [X,Y,T]):raise ValueError('Stage I requires the specified complete observations; do not silently fill missing speeds')
 trace=[]
 def evaluate(a,idx=None):
  U,F,G=transfer(float(a),Kref,Ceq,Jg,n=X.shape[1],dt=dt);x=X if idx is None else X[idx:idx+1];y=Y if idx is None else Y[idx:idx+1];t=T if idx is None else T[idx:idx+1];r=y-x@F.T-t@G.T;r=r-r@U@U.T;return np.mean(r*r,axis=1)
 matrix=np.array([evaluate(a) for a in GRID]).T;information=[]
 for i in range(n):
  def f(a):
   v=float(evaluate(a,i)[0]);trace.append({'scope':'local','window_index':i,'alpha':float(a),'objective':v});return v
  value,a,ok=optimize(f,GRID,matrix[i]);h=.01*a;curv=(f(a+h)+f(a-h)-2*f(a))/(h*h);info=max(curv,0)*a*a;boundary=int(np.argmin(matrix[i])) in [0,len(GRID)-1];eligible=not boundary and info>0 and np.isfinite(info);meta[i].update(alpha_local=a,information=info,eligible=eligible,at_boundary=boundary,optimization_converged=ok);information.append(info if eligible else 0.)
 info=np.array(information);ids=np.flatnonzero(info>0)
 if not len(ids):result={'status':'NO_ELIGIBLE_WINDOWS','alpha_hat':None,'Keq_estimated_Nm_rad':None,'eligible_windows':0,'at_boundary':None}
 else:
  w=info[ids] if weighting=='IWJP' else np.ones(len(ids));w=w/w.sum()
  def f(a):
   v=float(w@evaluate(a)[ids]);trace.append({'scope':'joint','window_index':-1,'alpha':float(a),'objective':v});return v
  value,a,ok=optimize(f,GRID,w@matrix[ids]);result={'status':'OK' if ok else 'OPTIMIZER_FAILURE','alpha_hat':float(a),'Keq_estimated_Nm_rad':float(a*Kref),'eligible_windows':len(ids),'at_boundary':bool(a<=.200001 or a>=2.999999),'objective_min':float(value)}
 saved_weights=np.zeros(n)
 if len(ids):saved_weights[ids]=w
 for item,weight in zip(meta,saved_weights):item['joint_weight']=float(weight)
 result.update(Jg=float(Jg),Ceq=float(Ceq),Kref=float(Kref),weighting=weighting,window_seconds=12,sampling_Hz=1/dt,total_windows=n,reference_used_for_fit=False,runtime_seconds=time.perf_counter()-start)
 if output is not None:
  output=Path(output);output.mkdir(parents=True,exist_ok=True);(output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');pd.DataFrame(meta).to_csv(output/'window_profiles.csv',index=False);pd.DataFrame(trace).to_csv(output/'optimization_trace.csv',index=False);np.savez_compressed(output/'actual_profiles.npz',alpha=GRID,objectives=matrix)
 return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,nargs='+',required=True);p.add_argument('--parameters',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--weighting',choices=['IWJP','EWJP'],default='IWJP');a=p.parse_args();par=json.loads(a.parameters.read_text());K0=np.array(par['K0']);C=np.array(par['C']);Kref=1/np.sum(1/K0);Ceq=np.sum(C/K0**2)/np.sum(1/K0)**2;result=identify({f.parent.name+'_'+f.stem:read_observation(f) for f in a.inputs},par['J'][-1],Ceq,Kref,a.output,a.weighting)
 if result['status']=='OK':
  mapped={'J':par['J'],'C':par['C'],'K':(np.array(par['K0'])*result['alpha_hat']).tolist(),'K0':par['K0'],'alpha':result['alpha_hat']};(a.output/'mapped_parameters.json').write_text(json.dumps(mapped,indent=2))
 print(result)
