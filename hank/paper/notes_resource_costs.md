# What one extension gate costs, in T states

Working note for the rewrite (2026-12-29; CS footnote updated 2027-01-01 with the exact counts of `notes_q_t_vs_counts.md`, section 11). The gate counts say how many extension gates a
circuit needs. This note asks what each one may cost before Clifford+T is cheaper.

**Break-even** = mean T count / mean count of the other gate, at eps = 1e-3, over 250 general
Z rotations (exact minima, from the 1e-3 columns of `paper/tables/tab_gate_counts.tex`; the Break-even column of that table is at eps = 1e-4). One use of the gate must cost
less than this many T states to win.

| Gate | Break-even | Published cost of one gate | Verdict today |
|---|---|---|---|
| T | 1 | 1 (cultivation [1]) | baseline |
| P(pi/8) = sqrt(T) | 2.1 | cultivated sqrt(T) state ~10x a T state, plus 0.5 T for the correction [2]; or by catalysis, 5 T per 2 gates plus one reusable sqrt(T) state [2] | loses on these numbers, narrowly by catalysis (2.5 vs 2.1); see the update below |
| P(2pi/9), general angles | 2.2 | none found | open; see below |
| P(2pi/9), 9th/18th-root phases | 11 | none found | the most promising case |
| T24 | 4.0 | none found | open; no protocol known |
| tau60 (icosahedral base) | 5.6 | none; its authors say the comparison with T cannot be settled until a protocol exists [3] | open |
| T12 (Hurwitz base) | 3.1 | none found | open |
| Random gate | 4.8, with g and g^-1 at one gate each; its inverse is not a Clifford conjugate, so two resource states are needed (with g alone about 3.9, estimated from the growth, 23 against 47, not computed) | none; benchmark only | not a proposal |
| CS (two qubits) | ~0.9 (*) | direct cultivation: 0.61-0.79 of a three-T route in qubit-ticks, i.e. ~1.8-2.4 T; 0.98-1.28 of it in active locations, 1.08-1.46 with idle noise, i.e. up to ~4.4 T [4] | loses for general two-qubit unitaries |

(*) From the growth in distinct operations per gate on two-qubit Clifford at equal depth, 8.17 for CS against 9.68 for T(x)1 at the fifth gate
(`notes_q_t_vs_counts.md`): 0.93. An earlier version said 2.8, from Q_T, which does not rank real counts. This is an
asymptotic estimate. Exact counts (section 11 there) give a ratio of falls per gate of 0.96(2), with CS still ahead up to six gates (one CS = 1.06(2) T(x)1 at n = 6).

**At eps = 1e-4** the break-evens barely move for general angles (sqrt(T) 2.1, P(2pi/9) 2.2,
T24 4.2, random 5.1; T12 at most 3.2, because one of 250 targets needs more than 13 gates). For the root
phases P(2pi/9) rises from 11 to 16. tau60 needs at least 6.8 gates on average (249 of 250 solved within 7), so its break-even is at most 5.6.

## Update: sqrt(T) no longer clearly loses

Ref. [8] gives fault-tolerant sqrt(T) state preparation and injection, and reports that access to
sqrt(T) lowers the space-time cost of synthesising Haar-random rotations by about 20-30% against
Clifford+T. So the sqrt(T) row above reflects ref. [2] only: with better preparation, a set holding
both T and sqrt(T) does come out ahead. Ref. [9] gives codes with transversal fine dyadic Z
rotations (Clifford-hierarchy angles), which helps pi/8, pi/16, ... but not 2pi/9 or 2pi/5.

## Points that matter for the claims

- **P(2pi/9) lies in no finite level of the Clifford hierarchy.** Injecting its state fails half
  the time and then needs P(4pi/9), then P(8pi/9), and so on, never ending in a Clifford. That is
  2 resource states per gate on average, of different angles, so each state must cost under
  1.1 T for general angles, or 5.5 T for the root phases. (Our argument, not from a paper.)
- **The root-phase advantage grows with precision**, because P(2pi/9) makes those phases exactly
  while the T count keeps rising. That break-even is at eps = 1e-3 and only goes up.
- **Falling back on Clifford+T to build the new gate defeats the purpose**: one P(2pi/9) or T24
  would itself take about 28 T gates or more at eps = 1e-3.
- **Direct preparation of arbitrary rotations** [5] reports 1e2-1e4 lower overhead than synthesis
  for small, high-level dyadic angles. Its cost grows exponentially for large angles, so those
  factors must not be quoted for 2pi/9.
- The sqrt(T) comparison counts sqrt(T) only. With T and sqrt(T) at one gate each the mean count is 6.9, 11.1, 15.3 at eps = 1e-2, 1e-3, 1e-4, 2.5 times fewer than T (2.1 for sqrt(T) alone;
  `sweep_runs/packed/gate_counts/P(pi_8)^k.npz`). With separate costs for the two it has not been computed. Ref. [6] says sqrt(T) nearly halves the count.
  Published number-theoretic synthesis agrees (second check, 2027-01-01): Kliuchnikov, Lauter, Minko, Paetznick, Petit, arXiv:2203.10064, Tab. 1, diagonal targets: 1.21 log2(1/eps) + 1.18 gates for Clifford+sqrt(T)
  with T, sqrt(T) and T^(3/2) at one gate each, against 3.02 log2(1/eps) + 1.77 for Clifford+T, a factor 2.5; with sqrt(T) and T^(3/2) at four T each the count is 3.03 log2(1/eps) + 2.48, no gain. With measurement
  (their fallback method) the two are 0.42 log2(1/eps) + 2.68 and 1.03 log2(1/eps) + 5.75. The d=2 counts here allow g^-1 as a gate; the d>=3 growth and exact counts use g only.
- **d=3:** distillation of the qutrit T gate has yield exponent 1.51 with the [[20,7,2]]_3 code [7],
  against 2.46 for 15-to-1 on qubits. That is an asymptotic yield, not a spacetime cost. No
  qutrit spacetime cost was found.
- **Prior art to cite:** ref. [3] already compares gate counts for tau60 and T (at most 40 against
  233 at 1e-10, worst case). Our counts are exact, per target, and cover more gates.

## Safe wording for the paper

Alternative extensions reduce the number of non-Clifford gates by 2-6x for Z rotations by general angles, and P(2pi/9) reduces it
by 11x or more for ninth- and 18th-root phases at eps <= 1e-3 (7x at 1e-2; the 21 root-phase targets are 15 distinct rotations). With published state-preparation costs, the only one reported
to beat Clifford+T for general rotations is sqrt(T) used alongside T, by about 20-30% [8].

## Sources

Relevant passages were extracted from the full PDFs, not read end to end; check numbers before citing.

1. Gidney, Shutty, Jones, arXiv:2409.17595
2. Chen, da Silva Fonseca, Sornborger, arXiv:2606.10430 (the "about a factor 10x" is their
   summary of their Table II; volume and error rate are both ~10x worse)
3. Kubischta, Teixeira, arXiv:2305.07023 (read through a page summary; check quotes)
4. Min, Heo, arXiv:2609.09993v4
5. Choi, Chong, Englund, Ding, arXiv:2303.17380
6. Yoshioka et al., arXiv:2510.08290
7. Prakash, Saha, arXiv:2403.06228, Quantum 9, 1768 (search excerpt only)
8. Yenilen, Mueller, Rispler, arXiv:2608.25797
9. Dastbasteh, Otxoa, Crespo, Etxezarreta Martinez, arXiv:2608.11160
