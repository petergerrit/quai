OPENQASM 2.0;
include "qelib1.inc";
// BT: exp(-i tau H_E) after the published Fourier transform, up to a global phase
// group element = ordered product of generators with digits a b c d (pair dh dl: 00, 01, 10 = 0, 1, 2); see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 8 Toffoli, 3 rotations that are not multiples of pi/4
gate phase_bt(tau) a,b,c,dh,dl,anc_o,anc_w,anc_v,anc_k
{
  x b;
  x c;
  ccx b,c,anc_o;
  x a;
  ccx a,anc_o,anc_w;
  x a;
  cx dh,dl;
  ccx anc_w,dl,anc_v;
  ccx a,dl,anc_k;
  u1(-6*tau) anc_k;
  cx a,anc_v;
  u1(-4*tau) anc_v;
  cx a,anc_v;
  cx a,anc_v;
  cx anc_w,anc_v;
  u1(8*tau) anc_v;
  cx a,anc_v;
  cx anc_w,anc_v;
  ccx a,dl,anc_k;
  ccx anc_w,dl,anc_v;
  cx dh,dl;
  x a;
  ccx a,anc_o,anc_w;
  x a;
  ccx b,c,anc_o;
  x c;
  x b;
}
qreg q[5];
qreg anc[4];
phase_bt(0.7) q[0],q[1],q[2],q[3],q[4],anc[0],anc[1],anc[2],anc[3];
