# The limit of delta(t) for Clifford + P(pi/4) at d = 2

Status: checked 2026-12-30 by four independent AI referees (algebra; automorphic forms; analysis; one who derived and tested the statement without seeing this note), each checked by a second one. No error found; their repairs are
in the text. Read and approved by the user on 2026-12-31. Numbers: `experiments/clifford_t_limit.py`.

What is known and what is not. The bound of Step 3 is known: |a| <= (t + 1) N(P)^(t/2) in arXiv:1704.02106, Eq. (3.10), and explicitly for Clifford + T in arXiv:2609.37368, Sec. V, "Input (R)". Not found in the literature (a search,
not a proof of absence): the bound on all of L^2_0(G), that is for the 24-element average, the value 2 sqrt(2)/3 as the limit of delta(t), and the limit 53.96 of Q_T. 

Sarnak's 2015 letter to Aaronson and Pollington (read in full 2026-12-31, version typeset 2022) has the framework for Clifford + T, example (iii), pp. 4-7: quaternions over Q(sqrt 2), the prime over 2, <H, T> = the arithmetic group,
T moves the base vertex of the 3-regular tree to a neighbour, C fixes it, the group is transitive on the tree, and the Ramanujan conjectures "are known" for definite quaternion algebras over totally real fields. So Step 2 and the idea
of Step 3 are his: cite him first. He uses them for the covering exponent, 4/3 <= K <= 2. The bound on eigenvalues, his Eq. (26), is written only for his example p = 5, with "similar" for the others. The letter does not
contain the average over c T c^-1, its norm on functions that are not C-invariant, the number 2 sqrt(2)/3, or a limit of a t-dependent gap.

## Statement

G = PU(2) = SO(3). C < G is the image of the one-qubit Clifford group, |C| = 24, C = S4 (rotations of the cube). T = P(pi/4) = diag(1, e^(i pi/4)), a rotation by pi/4 about z.
rho is the left regular representation on L^2(G), L^2_0(G) the functions of mean 0. M = (1/24) sum over c in C of rho(c T c^-1). delta(t) = norm of M on the irreps V_j, 1 <= j <= t (the pairs
U^(t,t) contain exactly the integer spins j <= t). This is the delta(nu, t) of arXiv:2505.00683 for S_T = {c T c^-1}, uniform over c in C.

**Theorem.** sup over t of delta(t) = lim delta(t) = 2 sqrt(2)/3 = 0.942809..., and delta(t) <= 2 sqrt(2)/3 for every t. With N = 24, Q_T = log 24 / log(1/delta) -> log 24 / log(3/(2 sqrt 2)) = 53.96.

The convention N = 24: S_T has only 6 distinct elements in G (rotations by +-pi/4 about x, y, z), each reached from 4 elements c. M is the same either way. N = |C| = 24 follows the T-QCO appendix of arXiv:2505.00683; its general
definition, log|S| with S a set, would give log 6 and the limit 30.42.

M is self-adjoint, because T^-1 = X T X^-1 in G with X in C. M commutes with rho(C). So L^2_0(G) splits into the C-isotypic sectors A1 (invariant), A2, E, T1 (vector), T2, and M can be bounded on each.

## Step 1. The sectors other than A1 (elementary)

Let P_chi be the projector on the vectors on which the quarter turn about z acts by chi in {1, i, -1, -i}. rho(T) has eigenvalues e^(-i pi m/4) on weight m, and m mod 4 fixes chi. The Hermitian part
K = (rho(T) + rho(T^-1))/2 = cos(pi m/4) has norm at most 1 for chi = 1 (m = 0 mod 4), 1/sqrt 2 for chi = i, -i (m odd) and 0 for chi = -1 (m = 2 mod 4).
M = (1/24) sum_c rho(c) K rho(c)^-1. For f in the sector sigma,

|<M f, f>| <= sum_chi |K|_chi (1/24) sum_c |P_chi rho(c)^-1 f|^2 = |f|^2 sum_chi |K|_chi mult(chi in sigma restricted to C4)/dim sigma (Schur).

| sigma | characters of C4 | bound |
|---|---|---|
| A2 | -1 | 0 |
| E | 1, -1 | 1/2 |
| T1 | 1, i, -i | (1 + sqrt 2)/3 = 0.8047 |
| T2 | -1, i, -i | sqrt(2)/3 = 0.4714 |

All are below 2 sqrt(2)/3. For A1 the bound is 1, which says nothing.

## Step 2. The tree

(Sarnak's 2015 letter, pp. 6-7, has this step.) F = Q(sqrt 2), p = (sqrt 2), the only prime over 2, residue field F_2. D = Hamilton quaternions over F, ramified exactly at the two real places. O = the maximal order of arXiv:1704.02106, Sec. 4.1.3, with
O^x/O_F^x = C (there). D_p = M_2(F_p). X = the tree of PGL_2(F_p): every vertex has 3 neighbours. v0 = the vertex fixed by O_p^x.
Gamma = (O[1/sqrt 2])^x / (O_F[1/sqrt 2])^x, embedded in G by one real place.
(a) The stabiliser of v0 in Gamma is C: such an element is, after scaling by a power of sqrt 2, in O^x.
(b) T is the class of 1 + (1 + i)/sqrt 2 in O, of norm 2 + sqrt 2 = sqrt 2 (1 + sqrt 2), so of valuation 1: T is in Gamma and T v0 is a neighbour of v0.
(c) C permutes the 3 neighbours of v0 transitively: the stabiliser of T v0 in C is C n T C T^-1 = D4 (order 8).
(d) So <C, T> is transitive on the vertices and contains the stabiliser of v0, hence <C, T> = Gamma.

## Step 3. The sector A1, upper bound

For C-invariant f put F(g, gamma v0) = (rho(gamma) f)(g) = f(gamma^-1 g), well defined because f is C-invariant. F is invariant under the diagonal action of Gamma on G x X. This identifies L^2(G)^C with L^2(Gamma\(G x X)), up to normalisation, and by (c)
M f = (1/3)(sum of F over the three neighbours of v0) = (1/3) A F, A the Hecke operator at p. In V_j with j >= 1 this is the action of A on vectors that generate, under D^x(A_F), infinite-dimensional automorphic
representations of D^x with trivial central character, of type V_j at one real place, trivial at the other, unramified at every finite place. In detail: F and O have class number 1 (arXiv:1704.02106, Sec. 4.1), so
D^x(F)\D^x(A_F)/(A_F^x prod_(v finite, v != p) O_v^x) = Gamma\(PU(2) x PU(2) x PGL_2(F_p)), and L^2(Gamma\(G x X)) is the subspace of functions invariant under the second PU(2) and under O_p^x.
None of these representations is one-dimensional, because the component V_j has dimension 2j + 1 > 1. Hence Jacquet-Langlands gives cuspidal Hilbert modular forms over F
of level 1 and weights (2j + 2, 2). The weights are at least 2 and congruent mod 2, so the Ramanujan conjecture holds at p (Blasius 2006, Theorem 1, arXiv:math/0511007): the Hecke eigenvalues satisfy |a| <= 2 sqrt 2.
(Blasius is the reference to cite: Eq. (3.10) of arXiv:1704.02106 names only Deligne, whose theorem is for forms over Q. As 2j + 2 > 2, only the easier case of Blasius' proof is needed, his Sec. 4.1. V_j^C = 0 for
j = 1, 2, 3, 5, 7, 11; the first form is at j = 4, with a = 1/2.)
So |M| <= 2 sqrt(2)/3 on V_j^C for all j >= 1. With Step 1, delta(t) <= 2 sqrt(2)/3 for all t.

## Step 4. Lower bound

Gamma acts on G by translations, freely, and G has no atoms. For a finite set of gamma take a ball B so small that its translates are disjoint; the functions sum_gamma a_gamma 1_(gamma B), made mean zero at a cost that
vanishes with the size of B, show that the left regular representation of Gamma on l^2(Gamma) is weakly contained in L^2_0(G). So sup_t delta(t) >= norm of M on l^2(Gamma) >= its norm on the functions invariant under C from the left, where M is
A/3 on l^2(C\Gamma) = l^2 of the vertices of X, via C gamma -> gamma^-1 v0 (Step 2: Gamma is transitive and C is the stabiliser of v0), with norm 2 sqrt(2)/3 (Kesten). delta(t) never decreases, so the limit equals the supremum.

## Numerical checks

The referees' own programs: the largest norm on the invariant vectors for every j up to 640 is 0.942727 (j = 387), below 0.942809; samples up to j = 1500 give no violation. The other sectors stay at or below the bounds of Step 1.
The numbers of cosets at T-count n are 3 * 2^(n-1) for n = 1 to 8 (exact arithmetic), as on the tree. At t = 500, Q_T = 53.88; the "~52" printed in arXiv:2505.00683 is not this value and must not be quoted as a confirmation.
