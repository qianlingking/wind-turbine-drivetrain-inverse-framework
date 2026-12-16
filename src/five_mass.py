from reproduce import *
from scipy.linalg import expm
def loads(t,kind):
    if kind=='weak':ta=3e6+2e4*np.sin(2*np.pi*.02*t);tg=3e6+1e4*np.sin(2*np.pi*.03*t)
    elif kind=='multisine':ta=3e6+3e5*np.sin(2*np.pi*.23*t)+1e5*np.sin(2*np.pi*1.1*t);tg=2.8e6+2e5*np.sin(2*np.pi*.31*t)
    elif kind=='smooth_transition':ta=3e6+6e5*np.tanh((t-60)/10)+1.5e5*np.sin(2*np.pi*.17*t);tg=3e6+3e5*np.tanh((t-60)/12)
    elif kind=='gust':ta=3e6+1e6*np.exp(-.5*((t-60)/3)**2)+1e5*np.sin(2*np.pi*.27*t);tg=3e6+5e5*np.exp(-.5*((t-63)/4)**2)
    elif kind=='calibration':ta=3e6+2e5*np.sin(2*np.pi*.19*t+.6);tg=3e6+1e5*np.sin(2*np.pi*.29*t+.2)
    else:raise ValueError(kind)
    return ta,tg

def generate(kind,alpha,J,K0,C):
    t=np.arange(24001)*.005;ta,tg=loads(t,kind)
    # delta4 and omega5: all stiffness pairs have EXACTLY the same initial state,
    # not a new equilibrium computed from changed alpha.
    z0=np.r_[np.repeat(3e6,4)/K0,np.repeat(1.,5)]
    a=np.zeros((9,9));a[:4,4:]=np.column_stack([np.eye(4),np.zeros(4)])-np.column_stack([np.zeros(4),np.eye(4)])
    b=np.zeros((9,2));b[4,0]=1/J[0];b[8,1]=-1/J[4]
    for i in range(4):
        a[4+i,i]-=alpha*K0[i]/J[i];a[5+i,i]+=alpha*K0[i]/J[i+1]
        a[4+i,4+i]-=C[i]/J[i];a[4+i,5+i]+=C[i]/J[i]
        a[5+i,4+i]+=C[i]/J[i+1];a[5+i,5+i]-=C[i]/J[i+1]
    aug=np.zeros((13,13));aug[:9,:9]=a;aug[:9,9:11]=b;aug[9:11,11:]=np.eye(2)
    e=expm(aug*.005);z=z0.copy();states=[];u=np.column_stack([ta,tg])
    for i in range(len(t)):
        states.append(z.copy())
        if i<len(t)-1:z=e[:9,:9]@z+e[:9,9:11]@u[i]+e[:9,11:]@((u[i+1]-u[i])/.005)
    states=np.array(states);omega=states[:,4:];v=omega[:,:-1]-omega[:,1:];delta=states[:,:4];torque=delta*(alpha*K0)+v*C

    x=np.column_stack([t,omega[:,0],omega[:,-1],tg])[::10]
    y=np.column_stack([t,ta,torque,omega,delta])[::10]
    return x,y

if __name__=='__main__':
    kinds={'MC-G':'gust','MC-LE':'weak','MC-MS':'multisine','MC-ST':'smooth_transition'}
    for file in sorted((ROOT/'parameters').glob('M*.json')):
        ds=file.stem
        par=json.loads(file.read_text())
        x,y=generate(kinds.get(ds,'smooth_transition'),target(ds),*[np.array(par[k]) for k in ('baseline_J','K0','baseline_C')])
        np.testing.assert_allclose(x,read_obs(ds,'clean').values,rtol=1.e-8,atol=1.e-10)
        ref=pd.read_csv(DATA/'scoring'/ds/'reference.csv')
        np.testing.assert_allclose(y[:len(ref)],ref.values,rtol=1.e-8,atol=1.e-10)
        print(ds,'verified')
