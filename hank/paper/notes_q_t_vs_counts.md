# What Q_T can and cannot say, and d=4 beyond Clifford

Working note, 2026-12-29. Code: `swiftbot/tools/trace_bound.py`, `swiftbot/tools/coset_growth.py`.

## 1. A lower limit on delta that no base group can beat

The average over c of pi(c g c^-1) has the trace of pi(g), and a norm is at least |trace|/dimension. So for every
finite base group and every orientation

    delta(t) >= max over irreps of |chi(g)|/dim >= (|tr g|^2 - 1)/(d^2 - 1).

- Checked on 3035 (group, gate) pairs at d=2, 3, 4: no violations.
- It is reached exactly by T(x)1 (.8438) and T(x)T (.7105) on two-qubit Clifford at t=6, by most P(theta), and by
  T on the icosahedral group (.8047). For CS the limit is .600 and Clifford gives .625.
- So the large Q_T of gates near the identity comes from the gate, not from the base group.

## 2. Q_T does not rank real gate counts for named gates

Q_T is an upper bound, and it is loose for structured gates. The number of distinct operations reached with n gates
(modulo C) is a direct measure. If it grows by a factor r per gate, any circuit needs at least about
dim SU(d) log(1/eps)/log r gates.

| d=2, Clifford | Q_T (t=500) | growth r | fewer gates than T, from r | from exact counts (eps=1e-4) |
|---|---|---|---|---|
| T | 53.9 | 2.00 | 1 | 1 |
| sqrt(T) | 61.0 | 4.45 | 2.15 | 2.1 |

Q_T puts sqrt(T) behind T; the real count puts it ahead by a factor of two.

## 3. Sp(4,3) and 2.A7 with real two-qubit gates

Copies are lined up with the Clifford group: Sp(4,3) through the Paulis (12 copies), 2.A7 through a shared
Sigma(360x4) (64 copies). At t=3 every copy gives the same delta as Clifford (it is the limit of section 1).
The growth differs a lot (last column: gates needed relative to the same gate on Clifford, from log r):

| Base | Gate | Growth r | Fewer gates |
|---|---|---|---|
| Clifford | CS | 8.1 | 1 |
| Clifford | T(x)1 | 9.8 | 1 |
| Clifford | T(x)T | 33 | - |
| Sp(4,3) | CS | 245 | 2.6 |
| Sp(4,3) | T(x)1, 8 copies | 478 | 2.7 |
| Sp(4,3) | T(x)1, 4 copies | 89 | 2.0 |
| 2.A7 | CS | 385 | 2.8 |
| 2.A7 | T(x)1 | 201 | 2.3 |

- r is exact to two gates and sampled at the third (statistical error about 1-2%). It could still fall at later gates.
- This is the best possible count, not one achieved by a synthesis algorithm. At d=2 the two agree well.
- A subgroup's larger first step is not a gain: 2^4:A6 with T(x)1 starts at 30 and falls to 10, like Clifford.
- Neither group is ready to use. 2.A7 has a distance-3 code but not all Paulis; Sp(4,3) has the Paulis but no known
  distance-3 code. In both, the injection correction for these gates is generally outside the base group.

## 4. Correction to the cost note

The CS break-even of 2.8 T there came from Q_T. By growth (8.1 against 9.8), CS needs slightly *more* gates than T,
about 1.09 times, so its break-even is about 0.9 T, and the published CS costs (1.8-4.4 T) do not reach it.
