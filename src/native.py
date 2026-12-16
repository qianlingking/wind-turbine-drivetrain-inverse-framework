from reproduce import *
import struct,sys,zipfile,tempfile
from scipy.linalg import eigh,expm
from scipy.signal import butter,sosfiltfilt
def binary(p, requested):
    """Read FileID 3, matching the documented OpenFAST uncompressed layout.
    Only requested channels are returned. Other channel values are not used.
    Format reference: OpenFAST/python-toolbox pyFAST/input_output/fast_output_file.py
    """
    with Path(p).open('rb') as f:
        ident=struct.unpack('<h',f.read(2))[0]
        if ident!=3: raise ValueError(f'Expected verified FileID=3, got {ident}')
        nc,nt=struct.unpack('<ii',f.read(8));t0,dt=struct.unpack('<dd',f.read(16))
        nd=struct.unpack('<i',f.read(4))[0];description=f.read(nd).decode('ascii',errors='replace')
        names=[f.read(10).decode('ascii').strip() for _ in range(nc+1)]
        units=[f.read(10).decode('ascii').strip().strip('()') for _ in range(nc+1)]
        pos=f.tell();expected=pos+nt*nc*8
    if expected!=Path(p).stat().st_size: raise ValueError('Binary file length/header mismatch')
    arr=np.memmap(p,dtype='<f8',mode='r',offset=pos,shape=(nt,nc))
    d={'Time':t0+dt*np.arange(nt)}
    for c in requested:
        d[c]=np.asarray(arr[:,names.index(c)-1]).copy()
    return pd.DataFrame(d),dict(zip(names,units)),description

def processed(p, requested):
    d,units,desc=binary(p,requested)
    dt=np.median(np.diff(d.Time));fs=1/dt
    if len(d)!=38401 or not np.isclose(fs,160.) or not np.isclose(d.Time.iloc[-1],240.):
        raise ValueError('Expected complete 0..240-s,160-Hz native run')
    # Filter all 240s before discarding the fixed original 120s startup;
    # identical 8Hz/6th-order/zero-phase treatment for inputs and references.
    vals=sosfiltfilt(butter(6,8.,fs=fs,output='sos'),d[requested].to_numpy(),axis=0)[::8]
    out=pd.DataFrame(vals,columns=requested)
    out.insert(0,'time_s',np.arange(len(out))*.05-120.)
    out=out[out.time_s>=0].reset_index(drop=True)
    if len(out)!=2401: raise ValueError('Expected2401 evaluation points')
    return out,units,desc

R=np.array([1,75/19,(75/19)*(111/18),(75/19)*(111/18)*(95/24)])
D=np.array([.7,.533,.333,.333]);L=np.array([2,.5,.666,1.])

def model(n,damping):
    size=4*n+1
    mass=np.zeros(size); mass[::n]=J
    # Consistent torsional bar mass rho*polar_area*length/6 [[2,1],[1,2]].
    M=np.diag(mass); S=np.zeros((size,size))
    for s in range(4):
        inertia=7850*np.pi*D[s]**4/32*L[s]*R[s]**2
        for e in range(n):
            a=s*n+e; ix=np.ix_([a,a+1],[a,a+1])
            M[ix]+=inertia/n/6*np.array([[2,1],[1,2]])
            S[ix]+=K[s]*n*np.array([[1,-1],[-1,1]])
    vals,V=eigh(S,M); vals=np.maximum(vals,0);vals[0]=0
    assert np.all(np.linalg.eigvalsh(M)>0)
    assert np.allclose(S@np.ones(size),0,atol=.02)
    return M,S,vals,V

def forward(raw,n,damping):
    M,S,lam,V=model(n,damping)
    dt=float(np.median(np.diff(raw.Time)))
    ta=raw.RtAeroMxh.to_numpy();tg=raw.GenTq.to_numpy()*1000*97
    force=ta[:,None]*V[0]-tg[:,None]*V[-1]
    # Initial common speed from native t=0; quasistatic spring strains from Tg.
    theta=np.zeros(len(lam))
    for s in range(4):theta[s*n:(s+1)*n+1]=theta[s*n]-np.arange(n+1)*tg[0]/K[s]/n
    omega=np.ones(len(lam))*raw.RotSpeed.iloc[0]*np.pi/30
    q=V.T@M@theta;v=V.T@M@omega
    aa=[];bb=[];cc=[]
    tau=C[0]/K[0]*damping
    for w2 in lam:
        A=np.array([[0,1],[-w2,-tau*w2]])
        aug=np.zeros((4,4));aug[:2,:2]=A;aug[1,2]=1;aug[2,3]=1
        E=expm(aug*dt);a=E[:2,:2];b=E[:2,2]-E[:2,3]/dt;c=E[:2,3]/dt
        aa.append(a);bb.append(b);cc.append(c)
    A=np.array(aa);B=np.array(bb);G=np.array(cc)
    out=np.empty((len(raw),len(lam)));vel=np.empty_like(out)
    for i in range(len(raw)):
        out[i]=q@V.T;vel[i]=v@V.T
        if i+1<len(raw):
            nq=A[:,0,0]*q+A[:,0,1]*v+B[:,0]*force[i]+G[:,0]*force[i+1]
            nv=A[:,1,0]*q+A[:,1,1]*v+B[:,1]*force[i]+G[:,1]*force[i+1]
            q,v=nq,nv
    torque=(out[:,:-1]-out[:,1:])*np.repeat(K*n,n)+(vel[:,:-1]-vel[:,1:])*np.repeat(C*n*damping,n)
    features={}
    for s in range(4):
        seg=torque[:,s*n:(s+1)*n]
        for name,z in [('mean',seg.mean(axis=1)),('inlet',seg[:,0]),('outlet',seg[:,-1]),('mid',.5*(seg[:,(n-1)//2]+seg[:,n//2]))]:features[f'Ts{s+1}_{name}_Nm']=z
    features['omega1_reference_rad_s']=vel[:,0];features['omega5_reference_rad_s']=vel[:,-1]
    arr=np.column_stack(list(features.values()))
    arr=sosfiltfilt(butter(6,8,fs=160,output='sos'),arr,axis=0)[::8][2400:]
    frame=pd.DataFrame(arr,columns=list(features));frame.insert(0,'time_s',np.arange(len(frame))*.05)
    assert np.isfinite(arr).all() and len(frame)==2401
    return frame, np.sqrt(lam)/(2*np.pi)


def validate(archive):
    global J,K,C
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        for name in z.namelist():
            ds=name.split('/')[0]
            p=Path(tmp)/'run.outb'
            p.write_bytes(z.read(name))
            cols=['RotSpeed','GenSpeed','GenTq','RtAeroMxh','RotTorq']
            df,units,_=processed(p,cols)
            obs=read_obs(ds,'clean')
            ref=pd.read_csv(DATA/'scoring'/ds/'reference.csv')
            np.testing.assert_allclose(df[cols[:3]].values*[np.pi/30,np.pi/30/97,97000],obs.iloc[:,1:].values,rtol=1e-7,atol=1.e-7)
            np.testing.assert_allclose(df[cols[3:]].values*[1,1000],ref[['Ta','Ts1']].values,rtol=1e-7,atol=1.e-7)
            par=json.loads((ROOT/'parameters'/(ds+'.json')).read_text())
            J,K,C=map(np.array,(par['baseline_J'],par['K0'],par['baseline_C']))
            K*=target(ds)
            raw,_,_=binary(p,cols)
            result,_=forward(raw,8,1.)
            aux=pd.read_csv(DATA/'scoring'/ds/'auxiliary.csv')
            np.testing.assert_allclose(result.values,aux.values,rtol=1.e-7,atol=1.e-7)
            print(ds, 'inputs and native channels OK; auxiliary max abs',np.abs(result.values-aux.values).max(),flush=True)
if __name__=='__main__': validate(sys.argv[1])
