OPENQASM 2.0;
include "qelib1.inc";
// Q8: exp(-i tau H_E) in the irrep basis of the published Fourier transform (in its register layout), up to a global phase
// group element = ordered product of generators with digits a b c
// ancillas start and end in 0. 0 T, 4 Toffoli, 2 rotations that are not multiples of pi/4
gate phase_q8(tau) a,b,c,anc_o,anc_w
{
  x b;
  x c;
  ccx b,c,anc_o;
  x a;
  ccx a,anc_o,anc_w;
  x a;
  u1(2*tau) a;
  u1(8*tau) anc_w;
  x a;
  ccx a,anc_o,anc_w;
  x a;
  ccx b,c,anc_o;
  x c;
  x b;
}
qreg q[3];
qreg anc[2];
phase_q8(0.7) q[0],q[1],q[2],anc[0],anc[1];
