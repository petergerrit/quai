OPENQASM 2.0;
include "qelib1.inc";
// BT: |g>|h> -> |g>|g h>; reversed: |g>|h> -> |g>|g^-1 h>
// group element = ordered product of generators with digits a b c d (pair dh dl: 00, 01, 10 = 0, 1, 2); see matrices() in swiftbot/experiments/hopping.py
// ancillas start and end in 0. 0 T, 10 Toffoli, 0 rotations that are not multiples of pi/4
gate multiply_bt g_a,g_b,g_c,g_dh,g_dl,h_a,h_b,h_c,h_dh,h_dl
{
  cx g_dh,g_dl;
  cx h_c,h_b;
  ccx g_dh,h_b,h_c;
  cx h_c,h_b;
  ccx g_dl,h_b,h_a;
  ccx g_dl,h_c,h_b;
  ccx g_dl,h_b,h_c;
  cx h_c,h_b;
  ccx g_dh,h_b,h_c;
  cx h_c,h_b;
  cx g_dh,g_dl;
  cx g_dh,g_dl;
  cx g_dl,g_dh;
  cx h_dl,h_dh;
  ccx g_dh,h_dh,h_dl;
  cx h_dl,h_dh;
  cx g_dl,g_dh;
  x h_dh;
  ccx g_dl,h_dh,h_dl;
  x h_dh;
  cx h_dl,h_dh;
  ccx g_dh,h_dh,h_dl;
  cx h_dl,h_dh;
  cx g_dh,g_dl;
  cx h_b,h_c;
  ccx g_c,h_c,h_a;
  cx h_b,h_c;
  cx g_c,h_c;
  ccx g_b,h_b,h_a;
  cx g_b,h_b;
  cx g_a,h_a;
}
qreg q[10];
qreg anc[0];
multiply_bt q[0],q[1],q[2],q[3],q[4],q[5],q[6],q[7],q[8],q[9];
