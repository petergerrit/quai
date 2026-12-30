OPENQASM 2.0;
include "qelib1.inc";
// BO: exp(-i tau H_E) after the published Fourier transform, up to a global phase
// group element = ordered product of generators with digits a b c d (pair dh dl: 00, 01, 10 = 0, 1, 2) e; see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 10 Toffoli, 4 rotations that are not multiples of pi/4
gate phase_bo(tau) a,b,c,dh,dl,e,anc_o,anc_x3,anc_x1,anc_x2,anc_b
{
  x b;
  x c;
  ccx b,c,anc_o;
  cx dh,dl;
  x dl;
  ccx a,dl,anc_x3;
  cx anc_x3,dl;
  ccx dl,anc_o,anc_x1;
  x a;
  x anc_o;
  ccx a,anc_o,anc_x2;
  cx anc_x1,anc_x2;
  cx anc_x3,anc_x2;
  ccx anc_x2,e,anc_b;
  cx anc_x3,anc_x2;
  cx anc_x1,anc_x2;
  u1(-12.242640687119286*tau) anc_b;
  cx anc_x3,anc_b;
  u1(4.2426406871192857*tau) anc_b;
  cx anc_x3,anc_b;
  cx anc_x2,anc_b;
  u1(2*tau) anc_b;
  cx anc_x2,anc_b;
  cx anc_x1,anc_b;
  u1(6*tau) anc_b;
  cx anc_x1,anc_b;
  cx anc_x1,anc_x2;
  cx anc_x3,anc_x2;
  ccx anc_x2,e,anc_b;
  cx anc_x3,anc_x2;
  cx anc_x1,anc_x2;
  ccx a,anc_o,anc_x2;
  x anc_o;
  x a;
  ccx dl,anc_o,anc_x1;
  cx anc_x3,dl;
  ccx a,dl,anc_x3;
  x dl;
  cx dh,dl;
  ccx b,c,anc_o;
  x c;
  x b;
}
qreg q[6];
qreg anc[5];
phase_bo(0.7) q[0],q[1],q[2],q[3],q[4],q[5],anc[0],anc[1],anc[2],anc[3],anc[4];
