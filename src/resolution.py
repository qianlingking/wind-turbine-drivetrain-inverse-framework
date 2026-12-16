import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import ast,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import expm,svd
import diagnostics as c
def transfer(alpha,n=240,dt=.05,Kscale=1.,rcond=1e-10):
    K=K0*alpha*Kscale;A=np.zeros((8,8));B=np.zeros((8,3));A[:4,4:]=np.eye(4)
    for i in range(4):
        if i==0:
            A[4,0]-=K[i]/J[1];A[4,4]-=C[i]/J[1];B[4,0]=K[i]/J[1];B[4,1]=C[i]/J[1]
        else:
            j=i-1;A[4+j,j]-=K[i]/J[i];A[4+j,i]+=K[i]/J[i];A[4+i,j]+=K[i]/J[i+1];A[4+i,i]-=K[i]/J[i+1]
            A[4+j,4+j]-=C[i]/J[i];A[4+j,4+i]+=C[i]/J[i];A[4+i,4+j]+=C[i]/J[i+1];A[4+i,4+i]-=C[i]/J[i+1]
    B[-1,2]=-1/J[-1];aug=np.zeros((14,14));aug[:8,:8]=A;aug[:8,8:11]=B;aug[8:11,11:]=np.eye(3)
    E=expm(aug*dt);Ad=E[:8,:8];B0=E[:8,8:11];B1=E[:8,11:]
    integ=np.zeros((n,n))
    for i in range(1,n):integ[i,0]=dt/2;integ[i,1:i]=dt;integ[i,i]=dt/2
    identity=np.eye(n);state=np.zeros((8,2*n));Phi=np.eye(8);D=[];out=[]
    def inputs(i):
        a=np.zeros((3,2*n));a[0,:n]=integ[i];a[1,:n]=identity[i];a[2,n:]=identity[i];return a
    prev=inputs(0)
    for i in range(n):
        D.append(Phi[-1].copy());out.append(state[-1].copy())
        if i+1<n:
            nxt=inputs(i+1);state=Ad@state+B0@prev+B1@((nxt-prev)/dt);prev=nxt;Phi=Ad@Phi
    D=np.asarray(D);T=np.asarray(out);D/=np.maximum(np.linalg.norm(D,axis=0),1e-15)
    U,S,V=svd(D,full_matrices=False);rank=int((S>rcond*S[0]).sum());U=U[:,:rank]
    return D,U,S,T[:,:n],T[:,n:],rank
transfer5=transfer
r=c.R;rows=[]
for group in ['nominal14','OF-01-D80-native','OF-01-D90-native']:
 w=pd.read_csv(c.REF/group/'window_profiles.csv');datasets=w.dataset.drop_duplicates().tolist();p=json.loads((c.B/'parameters'/(datasets[0]+'.json')).read_text());J,K0,C=map(np.array,(p['baseline_J'],p['K0'],p['baseline_C']))
 def wrapped(a,Kref,Ceq,Jg,n=240,dt=.05):
  D,U,S,F,G,rank=transfer5(a,n,dt);return U,F,G
 old=c.model.transfer;c.model.transfer=wrapped
 result=c.model.identify({ds:c.obs(ds) for ds in datasets},*c.par(datasets[0]),r/'five_mass_refits'/group)
 c.model.transfer=old;result.update(group=group,E_K_pct=100*abs(result['alpha_hat']/c.truth(datasets[0])-1));rows.append(result);print(group,result['alpha_hat'],result['E_K_pct'],flush=True)
pd.DataFrame(rows).to_csv(r/'five_mass_reference_refits.csv',index=False)
