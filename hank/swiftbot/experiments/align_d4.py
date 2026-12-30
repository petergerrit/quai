"""Copies of Sp(4,3) and 2.A7 lined up with the two-qubit Clifford group.

    PYTHONPATH=. python swiftbot/experiments/align_d4.py {sp43|s7f} OUTDIR

Sp(4,3): copies containing every two-qubit Pauli (12, one Clifford class).
2.A7: copies sharing a Sigma(360x4) with the Clifford group (64, two classes).
Writes al4_<group>.npz with V such that V G V^dag is the aligned copy.
"""
import sys,time,numpy as np
from itertools import product
from swiftbot.tools.generators import generators,projective_closure,_keys,_su
t0=time.time(); say=lambda *a:print(f'[{time.time()-t0:.0f}s]',*a,flush=True)
X=np.array([[0,1],[1,0]],complex);Z=np.diag([1,-1]).astype(complex);I=np.eye(2,dtype=complex)
K=lambda Ms:_keys(np.array([_su(M) for M in Ms]))
which=sys.argv[1]; G=projective_closure(generators(which)); C=projective_closure(generators('clifford2')); Ck=set(K(C)); say(which,len(G),len(C))
def inter(As,Bs):
    """unitary V with B V = lam V A for each pair, any central phases"""
    out=[]; As=[_su(a) for a in As]; Bs=[_su(b) for b in Bs]
    for ph in product(*[(1,1j,-1,-1j)]*len(As)):
        M=np.concatenate([np.kron(B,np.eye(4))-p*np.kron(np.eye(4),A.T) for A,B,p in zip(As,Bs,ph)])
        u,s,v=np.linalg.svd(M)
        if s[-1]<1e-8 and s[-2]>1e-6: V=v[-1].conj().reshape(4,4); out.append(V/np.sqrt(np.trace(V@V.conj().T).real/4))
    return out
Vs=[]
if which=='sp43':
    # involutions with zero trace; build a Heisenberg set x1,z1,x2,z2
    tr=np.abs(np.trace(G,axis1=1,axis2=2)); sq=G@G; inv=G[(tr<1e-9)&(np.abs(np.abs(np.trace(sq,axis1=1,axis2=2))-4)<1e-9)]; say('traceless involutions',len(inv))
    def comm(a,B):  # +1 commute, -1 anticommute
        c=np.einsum('ij,njk->nik',a,B); d=np.einsum('nij,jk->nik',B,a); r=np.einsum('nij,nij->n',c,d.conj())/4; return np.where(abs(r-1)<1e-9,1,np.where(abs(r+1)<1e-9,-1,0))
    rng=np.random.default_rng(0)
    while not Vs:
        x1=inv[rng.integers(len(inv))]; z=inv[comm(x1,inv)==-1]
        if not len(z): continue
        z1=z[rng.integers(len(z))]; r=inv[(comm(x1,inv)==1)&(comm(z1,inv)==1)]
        if not len(r): continue
        x2=r[rng.integers(len(r))]; r2=r[comm(x2,r)==-1]
        if not len(r2): continue
        Vs=inter([x1,z1,x2,r2[0]],[np.kron(X,I),np.kron(Z,I),np.kron(I,X),np.kron(I,Z)])[:1]
else:
    rng=np.random.default_rng(0); W=[(0,),(1,),(0,1),(0,0,1),(0,1,1),(0,1,0,1,1),(0,0,1,1),(0,1,1,1)]
    def sig(a,b):
        o=[]
        for w in W:
            m=np.eye(4)
            for q in w: m=m@(a,b)[q]
            o.append(round(abs(np.trace(m)),5))
        return tuple(o)
    def pairs(H,n,cap):
        d={}
        for _ in range(n):
            a,b=H[rng.integers(len(H))],H[rng.integers(len(H))]; s=sig(a,b)
            d.setdefault(s,[]); 
            if len(d[s])<cap: d[s].append((a,b))
        return d
    # A6 inside G: point stabiliser; find one pair generating order 360
    while True:
        a,b=G[rng.integers(len(G))],G[rng.integers(len(G))]
        try: H=projective_closure([a,b],limit=400) if 'limit' in projective_closure.__code__.co_varnames else projective_closure([a,b])
        except Exception: continue
        if len(H)==360: break
    say('order-360 subgroup of G found'); 
    # all pairs in the Clifford group with that signature
    s=sig(a,b); tc=np.abs(np.trace(C,axis1=1,axis2=2)).round(5); A=C[tc==s[0]]; B=C[tc==s[1]]; say('candidates',len(A),len(B))
    reps={}; # a up to Clifford conjugacy is enough
    done=set(); ar=[]
    for i in range(len(A)):
        k=K([A[i]])[0]
        if k in done: continue
        cl=np.einsum('nij,jk,nlk->nil',C,A[i],C.conj()); done|=set(_keys(np.array([_su(x) for x in cl]))); ar.append(A[i])
    say('classes of a',len(ar))
    for a2 in ar:
        ok=np.ones(len(B),bool)
        for w,q in zip(W[2:],s[2:]):
            m=np.broadcast_to(np.eye(4,dtype=complex),B.shape)
            for z in w: m=m@(a2 if z==0 else B)
            ok&=np.abs(np.abs(np.trace(m,axis1=1,axis2=2))-q)<1e-4
        say('  pairs matching',ok.sum())
        for b2 in B[ok]:
            Vs+=inter([a,b],[a2,b2])[:1]
say('alignments',len(Vs))
# distinct aligned groups up to Clifford conjugation
out=[];seen=set()
for V in Vs:
    A=np.array([V@x@V.conj().T for x in G]); k=_keys(np.array([_su(x) for x in A])); inC=np.array([q in Ck for q in k]); fs=frozenset(k)
    if fs in seen: continue
    n=0; new=[]
    gen=[V@x@V.conj().T for x in generators(which)]; base=fs; loc=[]
    for c in C[np.random.default_rng(1).permutation(len(C))]:
        kk=_keys(np.array([_su(c@x@c.conj().T) for x in gen])); 
        if any(all(q in f for q in kk) for f,_ in loc): continue
        f=frozenset(_keys(np.array([_su(x) for x in np.einsum('ij,njk,lk->nil',c,A,c.conj())]))); loc.append((f,c@V)); seen.add(f)
        if len(loc)*inC.sum()>=len(C): break
    out.append((int(inC.sum()),[v for _,v in loc])); say('class: overlap with Clifford',inC.sum(),'copies',len(loc))
np.savez(f'{sys.argv[2]}/al4_{which}.npz',**{f'c{i}':np.array(v) for i,(n,v) in enumerate(out)},overlap=[n for n,_ in out])
