OPENQASM 2.0;
include "qelib1.inc";
// Q8: |g>|h> -> |g>|g h>; reversed: |g>|h> -> |g>|g^-1 h>
// group element = ordered product of generators with digits a b c; see matrices() in swiftbot/experiments/hopping.py
// ancillas start and end in 0. 0 T, 2 Toffoli, 0 rotations that are not multiples of pi/4
gate multiply_q8 g_a,g_b,g_c,h_a,h_b,h_c
{
  cx h_b,h_c;
  ccx g_c,h_c,h_a;
  cx h_b,h_c;
  cx g_c,h_c;
  ccx g_b,h_b,h_a;
  cx g_b,h_b;
  cx g_a,h_a;
}
qreg q[6];
qreg anc[0];
multiply_q8 q[0],q[1],q[2],q[3],q[4],q[5];
