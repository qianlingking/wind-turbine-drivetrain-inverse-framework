import numpy as np
from types import SimpleNamespace
import time
from scipy.linalg import expm,expm_frechet
import stage2_five_mass_sppsi as legacy
def model_components(J,K0,C,masses=5):
 J=np.asarray(J,float);K0=np.asarray(K0,float);C=np.asarray(C,float)
 if masses==2:
  keq=1/np.sum(1/K0);ceq=np.sum(C/K0**2)/(np.sum(1/K0)**2)
  J=J[[0,-1]];K0=np.array([keq]);C=np.array([ceq])
 n=len(J);D=np.zeros((n-1,n))
 for i in range(n-1):D[i,i]=1;D[i,i+1]=-1
 ns=2*n-1;A0=np.zeros((ns,ns));Ak=np.zeros_like(A0)
 A0[:n-1,n-1:]=D;A0[n-1:,n-1:]=-((D.T*C)@D)/J[:,None]
 Ak[n-1:,:n-1]=-(D.T*K0)/J[:,None]
 B=np.zeros((ns,2));B[n-1,0]=1/J[0];B[-1,1]=-1/J[-1]
 scale=np.r_[np.ones(n-1),np.full(n,10.),1e8]
 return dict(J=J,K0=K0,C=C,n=n,ns=ns,A0=A0,Ak=Ak,B=B,scale=scale)

def transition(md,alpha,dt,derivative=False):
 ns=md['ns'];A=md['A0']+alpha*md['Ak'];aug=np.zeros((ns+4,ns+4));aug[:ns,:ns]=A;aug[:ns,ns:ns+2]=md['B'];aug[ns:ns+2,ns+2:]=np.eye(2)
 if derivative:
  direction=np.zeros_like(aug);direction[:ns,:ns]=alpha*md['Ak']
  E,dE=expm_frechet(aug*dt,direction*dt,compute_expm=True)
 else:E=expm(aug*dt)
 def extract(E):
  F,G,H=E[:ns,:ns],E[:ns,ns:ns+2],E[:ns,ns+2:]/dt
  M=np.zeros((ns+1,ns+1));M[:ns,:ns]=F;M[:ns,-1]=G[:,0]
  b=np.r_[H[:,0],1.]
  M[-1,-1]=1.
  sc=md['scale'];return M*sc[None,:]/sc[:,None],b/sc,np.r_[G[:,1]-H[:,1],0.]/sc,np.r_[H[:,1],0.]/sc
 out=extract(E)
 if derivative:
  # derivative has zero last-coordinate drift and zero derivative noise increment.
  F,G,H=dE[:ns,:ns],dE[:ns,ns:ns+2],dE[:ns,ns+2:]/dt
  M=np.zeros((ns+1,ns+1));M[:ns,:ns]=F;M[:ns,-1]=G[:,0];sc=md['scale']
  dout=(M*sc[None,:]/sc[:,None],np.r_[H[:,0],0.]/sc,np.r_[G[:,1]-H[:,1],0.]/sc,np.r_[H[:,1],0.]/sc)
  return out,dout
 return out

def prior(md,d,alpha):
 n=md['n'];K=md['K0']*alpha;tg=d.Tg_lss_Nm.iloc[0]
 m=np.r_[tg/K,np.linspace(d.omega1_obs_rad_s.iloc[0],d.omega5_obs_rad_s.iloc[0],n),0.]/md['scale']
 sd=np.r_[.5*max(abs(tg),1e6)/K,np.full(n,.01),1e6]/md['scale']
 return m,np.diag(sd**2)

def update(m,P,H,y,R):
 residual=y-H@m;V=H@P@H.T+R
 gain=np.linalg.solve(V,H@P).T;m=m+gain@residual
 I=np.eye(len(m))-gain@H;P=I@P@I.T+gain@R@gain.T
 return m,(P+P.T)/2,float(residual@np.linalg.solve(V,residual))

def predictions(md,q,alpha):
 n=md['n'];state=q*md['scale'];delta=state[:,:n-1];om=state[:,n-1:-1]
 a=np.asarray(alpha);K=md['K0']*(a[:,None] if a.ndim else a)
 return dict(Ta=state[:,-1],omega=om,delta=delta,Ts=delta*K+(om[:,:-1]-om[:,1:])*md['C'])

def rts(mf,Pf,mp,Pp,F,segments):
 ms=mf.copy()
 for lo,hi in segments:
  for k in range(hi-2,lo-1,-1):
   G=Pf[k]@F[k+1].T@np.linalg.pinv(Pp[k+1],rcond=1e-12,hermitian=True)
   ms[k]=mf[k]+G@(ms[k+1]-mp[k+1])
 return ms

def compare(d,exactK,j):
 started=time.perf_counter();md=model_components(j['J'],exactK,j['C']);N=len(d);nq=len(md['scale']);sc=md['scale']
 t=d.time_s.to_numpy();tg=d.Tg_lss_Nm.to_numpy();y=d[['omega1_obs_rad_s','omega5_obs_rad_s']].to_numpy()
 mf=np.empty((N,nq));mp=np.empty_like(mf);Pf=np.empty((N,nq,nq));Pp=np.empty_like(Pf);Fs=np.zeros_like(Pf)
 m,P=prior(md,d,1.);H=np.zeros((2,nq));H[0,4]=10;H[1,8]=10;R=np.eye(2)*j['sigma']**2
 segments=[(w*240,(w+1)*240 if w<9 else N) for w in range(10)]
 # Reuse the exact legacy FOH implementation and window-specific dt values.
 engine=SimpleNamespace(J=np.array(j['J']));trans=[]
 for lo,hi in segments:
  M,b,l,r=legacy.transition_matrices(engine,exactK,np.array(j['C']),float(np.median(np.diff(t[lo:hi]))))
  S=np.diag(sc);invS=np.diag(1/sc)
  trans.append((invS@M@S,invS@b,l,r))
 nis=[]
 for k in range(N):
  if k:
   w=min((k-1)//240,9);M,b,l,r=trans[w]
   u=(l*tg[k-1]+r*tg[k])/sc[:9]
   m=M@m+np.r_[u,0.];P=M@P@M.T+1e10*j['q_scale']*np.outer(b,b);Fs[k]=M
   if k%240==0:P=.5*(P+P.T)
  mp[k],Pp[k]=m,P;m,P,v=update(m,P,H,y[k],R);mf[k],Pf[k]=m,P;nis.append(v)
 filter_seconds=time.perf_counter()-started
 outputs={'IWJP-AKF':mf}
 a=time.perf_counter();outputs['IWJP-AKS-12s']=rts(mf,Pf,mp,Pp,Fs,segments);local_seconds=time.perf_counter()-a
 a=time.perf_counter();outputs['IWJP-AKS-full']=rts(mf,Pf,mp,Pp,Fs,[(0,N)]);full_seconds=time.perf_counter()-a
 return {k:predictions(md,x,1.) for k,x in outputs.items()}
