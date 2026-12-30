"""Check that Sigma(720x4) and Sigma(120x4)_1 lie inside Sp(4,3) up to conjugation, element by element.

python -m swiftbot.experiments.subgroups_of_sp43 s720x4 s120x41
"""
import sys,time,numpy as np
from collections import Counter
from swiftbot.tools.generators import generators, projective_closure
# trace profile of the lifted SU(4) class data: |tr g|^2 with (tr g)^4-type phase-free invariants
def prof(E):
    t=np.trace(E,axis1=1,axis2=2); t2=np.trace(E@E,axis1=1,axis2=2)
    return tuple(sorted(Counter((round(abs(a)**2,3)+0,round(abs(b)**2,3)+0,round((b*np.conj(a)**2).real,3)+0,round((b*np.conj(a)**2).imag,3)+0) for a,b in zip(t,t2)).items()))
irr=lambda E: np.mean(np.abs(np.trace(E,axis1=1,axis2=2))**2)
T={n:projective_closure(generators(n)) for n in sys.argv[1:]}
for n,E in T.items(): print(n,len(E),irr(E))
P={n:prof(E) for n,E in T.items()}
G=projective_closure(generators('sp43')); r=np.random.default_rng(2); t0=time.time(); f={}; k=0
while time.time()-t0<50 and len(f)<len(T):
    k+=1
    try: E=projective_closure(list(G[r.integers(len(G),size=2)]),cap=720)
    except Exception: continue
    p=prof(E)
    for n in T:
        if n not in f and len(E)==len(T[n]) and p==P[n]: f[n]=1; print('contained up to conjugation:',n,round(time.time()-t0),'s',flush=True)
print(k,'pairs',list(f))
# exact step: a unitary X with X a = phase x X, X b = phase y X for generators a,b of the found subgroup
def exact(E,F,a,b):
    inv=lambda M: np.abs(np.trace(M,axis1=-2,axis2=-1))
    xs=F[np.isclose(inv(F),inv(a))&np.isclose(inv(F@F),inv(a@a))]; ys=F[np.isclose(inv(F),inv(b))&np.isclose(inv(F@F),inv(b@b))]
    for x in xs:
        ok=np.isclose(inv(x@ys),inv(a@b))&np.isclose(inv(x@x@ys),inv(a@a@b))&np.isclose(inv(x@ys@ys),inv(a@b@b))
        for y in ys[ok]:
            su=lambda M: M/np.linalg.det(M)**.25
            A,B,X0,Y=map(su,(a,b,x,y)); I=np.eye(4)
            for p in range(4):
                for q in range(4):
                    K=np.r_[np.kron(I,A.T)-1j**p*np.kron(X0,I),np.kron(I,B.T)-1j**q*np.kron(Y,I)]
                    u,s,v=np.linalg.svd(K)
                    if s[-1]<1e-9:
                        X=v[-1].conj().reshape(4,4)*2
                        return X, s[-1]
    return None
r=np.random.default_rng(5); t0=time.time()
for n in f:
    while time.time()-t0<50:
        a,b=G[r.integers(len(G),size=2)]
        try: E=projective_closure([a,b],cap=720)
        except Exception: continue
        if len(E)!=len(T[n]) or prof(E)!=P[n]: continue
        o=exact(E,T[n],a,b)
        if o is None: print(n,'no intertwiner'); break
        X=o[0]; keyset=T[n]; Z=X@E@X.conj().T
        worst=max(4-np.abs(np.einsum('nij,ij->n',keyset.conj(),z)).max() for z in Z)
        print(n,'unitary',np.abs(X@X.conj().T-np.eye(4)).max(),'all elements matched to',worst); break
