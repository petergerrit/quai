"""Which groups contain an irreducible Pauli-type group (d^2 elements, projectively abelian, traceless)?"""
import numpy as np
from itertools import product
from swiftbot.tools.generators import CATALOGUE, generators, projective_closure
for name,B in CATALOGUE.items():
    d=B.d if hasattr(B,'d') else generators(name)[0].shape[0]
    if B.order<d*d: print(name,'order too small'); continue
    G=projective_closure(generators(name)); p=2 if d!=3 else 3
    I=np.eye(d); tr=lambda A:np.abs(np.trace(A,axis1=-2,axis2=-1))
    M=G[(tr(G)<1e-8)&np.isclose(tr(np.linalg.matrix_power(G,p)),d)]
    ab=np.sort(np.unique(np.round(tr(G)**2,3)))
    # commuting up to phase, grow greedily from each possible start
    def comm(a,B): return np.isclose(np.abs(np.einsum('nij,jk,nlk,il->n',B,a,B.conj(),a.conj())),d)
    best=1; rng=np.random.default_rng(0)
    for _ in range(300):
        if not len(M): break
        S=[M[rng.integers(len(M))]]; C=M[comm(S[0],M)]
        while True:
            H=projective_closure(S,cap=500); best=max(best,len(H) if (tr(H)>1e-8).sum()==1 else 1)
            inH=np.array([np.isclose(np.abs(np.einsum('nij,ij->n',H.conj(),c)),d).any() for c in C],bool)
            C=C[~inH] if len(C) else C
            C=C[[ (tr(h@c)<1e-8) for c in C for h in [H] ] and [bool((tr(H@c)<1e-8).all()) for c in C]] if len(C) else C
            if not len(C): break
            a=C[rng.integers(len(C))]; S.append(a); C=C[comm(a,C)]
        if best==d*d: break
    v2=[x for x in ab if x>1e-6 and abs(np.log(x)/np.log(p)-round(np.log(x)/np.log(p)))>1e-3]
    print(f"{name:9s} d={d} order {B.order:6d}  largest traceless abelian {best:3d}  contains Pauli group: {best==d*d}  non-Clifford |tr|^2: {v2}",flush=True)
