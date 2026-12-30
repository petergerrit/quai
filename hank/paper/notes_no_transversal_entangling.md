# No transversal entangling gate between blocks with the non-Clifford groups of our catalogue

Revised 2026-12-30 after an internal check (five referee passes, three sceptics per objection, one editor pass, and one further read-through, all by AI agents).
Not yet checked by a person.

## Statement

**Groups.** d is the logical dimension, G the group, S its perfect core (its last derived subgroup), all modulo phases.

| d | G | S | values of \|tr g\|^2 on G |
|---|---|---|---|
| 2 | icosahedral | A5 | 0, 0.382, 1, **2.618**, 4 |
| 3 | Sigma(60) | A5 | 0, 0.382, 1, **2.618**, 9 |
| 3 | Sigma(168) | PSL(2,7) | 0, 1, **2**, 9 |
| 3 | Sigma(360x3) | A6 | 0, 0.382, 1, **2.618**, 9 |
| 4 | Sigma(120x4)_1 | A5 | 0, 1, **3**, 16 |
| 4 | Sigma(168x4) | PSL(2,7) | 0, 1, 2, 16 |
| 4 | Sigma(720x4) | A6 | 0, 1, **3**, 4, 16 |
| 4 | 2.A7 | A7 | 0, 1, 2, 4, 16 |
| 4 | Sp(4,3) | PSp(4,3) | 0, 1, **3**, 4, **7**, 16 |

Bold: neither 0 nor a power of the prime p dividing d. These are the groups of our catalogue that are not inside a one-qubit,
one-qutrit or two-qubit Clifford group. The cores of Sigma(120x4)_1 and Sigma(720x4) alone, which are Sigma(60x4) and
Sigma(360x4), are inside the two-qubit Clifford group. A code for which only the core of Sigma(120x4)_1 or Sigma(720x4) is transversal is therefore not covered.

**Assumptions.**
- Two blocks. Block i is an exact code C_i with exactly one logical qudit of dimension d (no gauge or further logical qudits). The two codes may differ, but
  d is the same.
- Each code detects every error E on one site: P E P is proportional to P. Sites are finite-dimensional; their dimensions may differ.
- Block i has a group G_i from the table (same d, possibly G_1 different from G_2). Every g in G_i is implemented, up to phase, by a
  tensor product of single-site unitaries, which may vary from site to site. The full transversal group may be larger.

**Theorem 1.** Fix a one-to-one pairing of sites of block 1 with sites of block 2; some sites may stay unpaired. Let a gate be a
product of one unitary per pair (and per unpaired site) that preserves C_1(x)C_2. Then its logical action is A(x)B or SWAP.(A(x)B).
So it creates no entanglement between the logical qudits.

SWAP must be allowed: for two identical blocks paired site by site it is itself such a gate.

**Theorem 2 (group theory).** If a finite group H in PU(d^2) contains G_1 x G_2, acting on C^d(x)C^d, then every element of H is A(x)B or
SWAP.(A(x)B).

Theorem 1 follows from Theorem 2 and step 1.

## Proof

Write N = d^2, S = S_1 x S_2, and rho_i for the d-dimensional representation of S_i. It is a linear representation of the universal
central extension S~_i.

**Step 1. The logical group is finite.** Let P2 = P_1(x)P_2. An operator on one pair of sites is a sum of products A(x)B, and
P2 (A(x)B) P2 = c(A) c'(B) P2. So every error on one pair is detected, including correlated ones. The pair-local unitaries that commute
with P2 form a closed subgroup K of a compact group, so K is a compact Lie group with finitely many components. An element of its Lie algebra is
D = sum_j D_j with D_j on one pair, and D P2 = P2 D P2 = sum_j P2 D_j P2, a multiple of P2. So the identity component K_0 acts as a
phase, and the logical group H in PU(d^2) is a quotient of the finite group K/K_0. This is the Eastin-Knill argument, written out because
finiteness is needed and not only non-universality. H contains G_1 x G_2.

**Step 2. S is irreducible.** Each S_i is simple and rho_i is irreducible (computed: the mean of |tr|^2 over S_i is 1). Hence
rho_1(x)rho_2 is irreducible, and so is H.

**Step 3. Two facts about S.**

*(3a) Orbits.* If S_i and S_j both act nontrivially on one orbit of S, that orbit has at least 25 points. Proof: take an orbit O of S_i x S_j inside it. The orbits of S_i in O
have equal size, at least 5 (a nontrivial action of a simple group S_i needs at least 5 points). If there are several, S_j permutes them
transitively, so there are at least 5. If there is one, S_j centralises a transitive group, so it acts semiregularly, and
|O| >= |S_j| >= 60.

*(3b) Factorisations.* If S preserves a factorisation C^N = V(x)W with both dimensions greater than 1, it is the original one, in one order or
the other. Proof:
- The universal central extension of S_1 x S_2 is S~_1 x S~_2, since both are perfect. So V and W are linear representations of it, irreducible
  because V(x)W is. Hence V = V_1(x)V_2 and W = W_1(x)W_2.
- Restrict to S~_i: V_i(x)W_i is irreducible and equals rho_i.
- One of V_i, W_i is one-dimensional. For d = 2, 3 this is clear. For d = 4 the alternative is 2(x)2. A two-dimensional irreducible representation maps
  S_i onto a perfect finite subgroup of PU(2) = SO(3), so S_i = A5. But the centre -1 of 2.A5 acts on a product of two
  two-dimensional representations as (-1)(-1) = +1, while in rho_i it acts as -1 (computed: the core of Sigma(120x4)_1 has linear
  lift 2.A5, order 120).
- V and W are both nontrivial, so V = rho_1, W = rho_2 or the reverse. In the first case S~_2 acts trivially on V and irreducibly
  on W, so End(V)(x)1 is the commutant of S_2, as for the original factorisation. The other case is the same.

The lift matters. For the linear representation 2(x)2' of A5 (the catalogue's "A5", core of Sigma(120x4)_2), exchanging one two-dimensional factor between the blocks is an
entangling gate in a finite group.

Consequence: if H preserves such a factorisation, or permutes its two factors, H is local up to SWAP and we are done. (A perfect group fixes both factors.)

**Step 4. H is primitive.** Suppose H permutes k > 1 blocks of a decomposition of C^N transitively; k divides N. Then S, being irreducible, also
permutes them transitively.
- The orbits of S_i on the blocks have equal size m_i, since S permutes them transitively. So m_i divides k, and S_i has a subgroup
  of index m_i.
- Computed: among the powers of p up to 64, the only index greater than 1 in A5, A6, A7, PSL(2,7) or PSp(4,3) at its values of d is 8, for PSL(2,7) at d = 4. The
  subgroup is 7:3, the normaliser of a Sylow 7-subgroup, which is its own normaliser.
- Let J be the set of i with m_i = 8, and j > 0 its size (if j = 0 the action is trivial and k = 1). Let X be the stabiliser in S of one block. For i in J, X meets S_i in a
  group 7:3, normal in X, so X projects into its normaliser, which is the same 7:3. Hence X is the product of these groups 7:3 and of the
  S_i with i not in J, and k = 8^j.
- A block then has dimension 4^2/8^j. It is a representation of the S~_i with i not in J, all of whose constituents on C^N have dimension
  4^(2-j). So 4^(2-j) divides 4^2/8^j, that is 8^j divides 4^j, which is false.

**Step 5. The possible layers.** Let L be a minimal normal subgroup of H (modulo phases) and L^ its preimage in SU(N).
By Clifford's theorem and primitivity, C^N = A(x)B with L^ irreducible on A and trivial on B. H preserves this factorisation, and dim A > 1 because L is
not trivial. If dim B > 1, step 3b finishes the proof. So let L^ be irreducible. L is a power T^r of a simple group T.
- *T nonabelian, r > 1.* C^N is a product of r factors of equal dimension, permuted by H. So r = 2, or r = 4 with N = 16. S acts
  trivially on the factors because S_4 is solvable. For r = 2, step 3b finishes. For r = 4 it is impossible: a factor V of dimension 2 with W of dimension 8
  contradicts step 3b.
- *T cyclic of order p.* Elements of L^ commuting with all of L^ are scalar (Schur), so the commutator form on L is
  nondegenerate, |L| = p^(2m) and N = p^m. L is the m-qudit Pauli group modulo phases and H lies in the m-qudit Clifford group,
  of order p^(2m)|Sp(2m,p)| modulo phases. This is the two-qubit, two-qutrit or four-qubit group for d = 2, 3, 4. (The Weyl group over Z4 does not
  occur.)
- *T nonabelian, r = 1.* An element of H commuting with L modulo phases commutes with the perfect group [L^,L^], which is irreducible, so
  it is a phase. Hence H embeds in Aut(L). Out(L) is solvable, so the perfect group S lies in L. The quasisimple group [L^,L^] has an irreducible
  representation of degree N, whose restriction to S is rho_1(x)rho_2, and |S_1||S_2| divides |L|.

**Step 6. The Clifford case is impossible.**
- *Trace rule.* For a Clifford element g, |tr g|^2 is the trace of conjugation by g on the Pauli basis. Only Paulis P_v with v
  fixed by the symplectic part contribute, with g P_v g^-1 = chi(v) P_v. chi is a homomorphism on this fixed space, so the sum is 0 or
  the size of the space, a power of p.
- *A block with a bold entry.* If G_1 has g with |tr g|^2 bold, then g(x)1 is in H with |tr|^2 = d^2 |tr g|^2, neither 0 nor a power of p. The same for G_2. For Sigma(120x4)_1 and
  Sigma(720x4) such a g lies outside the core, so here all of G_1 x G_2 is needed, not only S.
- *Otherwise* both groups are Sigma(168x4) or 2.A7, and 7^2 divides |S_1||S_2|. The four-qubit group has order 2^24.3^5.5^2.7.17.

**Step 7. The quasisimple case is impossible.** Quasisimple groups with an irreducible representation, faithful modulo the centre, of degree N in characteristic 0
(**quoted**, see below; generic families solved by hand; list cross-checked in GAP):
- degree 4: A5, 2.A5, 2.PSL(2,7), 2.A6, 2.A7, 2.U4(2);
- degree 9: A6, 3.A6, A10, L2(8), L2(17), L2(19);
- degree 16: 2.A10, 2.A11, A17, L2(16), L2(17), 2.L2(17), 2.L2(31), L3(3), M11, M12.

Every S_i has order divisible by 5 or 7, so |S_1||S_2| is divisible by 25, 35 or 49. Only A10, 2.A10, 2.A11 and A17 pass this test.
- *A10 in degree 9, A17 in degree 16.* The representation is the permutation representation on n = 10 or 17 points minus the trivial one. It is irreducible on S
  only if S is 2-transitive. Then S is primitive, each S_i is transitive, and the other factor is semiregular, so of order at most n. But |S_i| >= 60.
- *2.A10 and 2.A11 in degree 16.* By (3a), S_1 and S_2 move disjoint sets of points. A5, A6, A7, PSL(2,7) and PSp(4,3) need at least
  5, 6, 7, 7 and 27 points, so with at most 11 points one factor is A5 on exactly 5 points. Its elements of order 3 are 3-cycles. In the
  degree-16 (spin) representation a 3-cycle is a rotation by 120 degrees in one plane, so |tr| = 16 cos 60 = 8 (GAP: -8 for the lift
  of order 3). In rho_1(x)rho_2 it is 4 |tr rho_i| = 4. Contradiction. QED

## Extensions with short proofs

**Corollary 1 (moving sites).** Theorem 1 also holds for gates U = W.pi, where pi is any permutation of the 2n sites and W is
pair-local for a pairing across the blocks. If both codes detect all errors on two sites (distance at least 3), W may use any pairing, including pairs
inside a block.
Proof: let L be the logical action of U. For k in S, implemented by site-local unitaries, pi k pi^-1 is site-local, so U k U^-1 is pair-local and preserves the
code. By Theorem 1, L S L^-1 lies in the local gates up to SWAP. It is perfect, so it fixes both logical factors. So S preserves
the image of the original factorisation under L^-1, which by (3b) is the original one. So L is local up to SWAP. With distance at least 3, step 1 holds for every pairing.

**Corollary 2 (changing the code).** The same proof covers a gate from C_1(x)C_2 to another pair C_1'(x)C_2' if both pairs satisfy
the assumptions at the same d. It does not cover switching to a code with a Clifford transversal group.

**Corollary 3 (ancillas and measurements inside a pair).** Let every pair undergo its own channel, independent of the other pairs, and let the total effect on the
code space be exactly a unitary L. Then L is local up to SWAP.
Proof: write each channel as a unitary on the pair and its own ancilla. Then V(|psi>|0>) = L|psi>(x)|e>, with |e> independent of psi by linearity. Both C_1(x)C_2(x)|0> and
C_1(x)C_2(x)|e> detect every error on one enlarged pair, and the proof of Corollary 1 applies with V in place of U.

**Three blocks.** *Status: found by one sceptic and re-derived by the editor; it has had less checking than Theorem 1.* Three
blocks with groups from the table at the same d, one unitary per triple of matching sites: the logical action is local up to a permutation of the three logical qudits.
Steps 1, 2 and 3a carry over. The changes are:
- *3b:* each factor V of a preserved factorisation is a product of a subset of the original three.
- *Step 4:* the same proof with 4^3 in place of 4^2.
- *Step 5, dim B > 1:* H acts on one and on two logical qudits separately, and Theorem 2 applies to the pair.
- *Step 5, r > 1:* then d^3 = a^r. If S fixes the r factors, 3b makes them the original three (a = d); a = 8, r = 2 and a = 2, r = 6 at d = 4 do not
  fit. S can move factors only for d = 4, a = 2, r = 6. By (3a) at most one S_i moves them. Another S_j fixes them, so its representation, 16 copies of rho_j, is a
  product of six two-dimensional ones. This forces S_j = A5. Let t of the six be nontrivial; t is odd because -1 acts as -1. At an element of order 5
  each nontrivial one has |tr| equal to phi or 1/phi, phi = (1+sqrt5)/2, while the whole trace is 16 in modulus. So the two kinds are equally many
  and t is even, a contradiction.
- *Step 6:* the bold entries work as before; 7^3 does not divide 2^12 |Sp(12,2)|, whose 7-part is 7^2.
- *Step 7:* degrees 8, 27, 64. |S_1||S_2||S_3| is divisible by 125, 175, 245 or 343. This leaves A28 (degree 27) and A65, 2.A10, 2.A14, 2.A15 and 2.J2 (degree 64).
  A28 and A65 fail by 2-transitivity. Three factors need at least 15 points, which excludes 2.A10 and 2.A14 and leaves 5+5+5 for
  2.A15, where a 3-cycle has |tr| = 32 against 16. For 2.J2 only A5 x A5 x PSL(2,7) passes, and its order equals |J2| = 604800, but J2 is simple.

## Not covered

- Four or more blocks jointly. (Circuits of two- and three-block gates of the kind above, each preserving the code, are covered.)
- A block with a table group next to a block with a smaller group. Finiteness alone does not exclude entangling gates there. If the second group is monomial (for
  example the Paulis), G and controlled-g generate a finite group. The group 2.J2 in dimension 6 contains Sigma(60) x (tetrahedral
  group) irreducibly (GAP). We know of no codes and physical gates that realise either.
- Approximate codes. Except for the exact Sp(4,3) code, our codes are known only numerically; for those the theorem concerns the
  exact code presumed to lie nearby.
- Gadgets with quantum or classical communication between different pairs, such as cat-state measurements.
- Subsystem codes and blocks with several logical qudits; different d on the two blocks.

## What is quoted

1. **List of low-degree representations** (step 7). G. Hiss and G. Malle, "Low-dimensional representations of quasi-simple groups", LMS
   J. Comput. Math. 4 (2001) 22-63, Theorem 1 with Tables 2 and 3, *together with* the corrigenda, LMS J. Comput. Math. 5 (2002) 95-126. The
   first paper omits L3(3), which has degree 16 and 27. A_n for n >= 14 and L2(q) for q not 9 are in the generic Table 2: A_n has degree n-1, L2(q) or its double cover
   q, q+-1 or (q+-1)/2. The result uses the classification of finite simple groups. This is the only deep input. The GAP library search is
   a cross-check, not a proof of completeness. For d = 2 only degree 4 is needed (classical, Blichfeldt; from memory).
2. **Solvable outer automorphism groups** (step 5). Needed only for the groups on these lists, where it can be read off the ATLAS.
3. **Textbook facts:** Clifford's theorem, Schur's lemma, universal central extensions of products of perfect groups, closed subgroups of compact Lie groups, finite
   subgroups of SO(3), uniqueness of the Pauli representation, the spin representations of A_n.

The structure theorem for primitive linear groups and the theorem on 2-transitive groups, quoted in the first version, are no longer used.

## What is computed

- From the explicit matrices (`swiftbot/tools/generators.py`): orders, cores, irreducibility, lifts and the |tr|^2 table.
- In GAP with its character table library: the lists in step 7 (`swiftbot/experiments/overgroups.g` for degrees 4, 9, 16; for all pairs and triples of groups and for
  degrees 8, 27, 64 `swiftbot/experiments/overgroups_lists.g`), all subgroup indices of A5, A6, A7 and PSL(2,7), maximal-subgroup indices of PSp(4,3) (27, 36, 40,
  40, 45), the orders of Sp(4,2), Sp(4,3), Sp(8,2), Sp(12,2), and the 3-cycle characters of 2.A10, 2.A11, 2.A15.
- By explicit unitary (`swiftbot/experiments/subgroup_check.py`): the catalogue's A5, Sigma(60x4), Sigma(120x4)_2 and Sigma(360x4) lie in the two-qubit Clifford group.

The matrix computations are in floating point, but only integers or well-separated values are read off.

## Changes from the first version

- Step 3 (now 4) used subgroup indices of S_1 for the product S_1 x S_2, omitted the case of 16 blocks, and overlooked the trivial two-dimensional representation. Repaired.
- Step 5 stated a dichotomy that is false for primitive groups in general (tensor-induced and mixed cases exist). It is now derived with a minimal normal subgroup.
- Step 1, the lifts and the splitting in step 4 (now 3b), the disjoint supports in A10 and A11, and the trace rule are now proved.
- The citation now includes the corrigenda and the generic table.
- The statement is narrower in wording (both blocks, one logical qudit, SWAP allowed, exact codes) and wider in content (different codes and groups, moved sites, local
  ancillas).
