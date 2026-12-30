OPENQASM 2.0;
include "qelib1.inc";
// Q8: exp(-i tau H_E) on group elements, H_E = sum over gamma in Gamma of (1 - R(gamma)), up to a global phase
// group element = ordered product of generators with digits a b c; see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 4 Toffoli, 2 rotations that are not multiples of pi/4
gate kinetic_q8(tau) a,b,c,anc_x0,anc_x1
{
  h a;
  h b;
  h c;
  x b;
  x c;
  ccx b,c,anc_x0;
  x b;
  x c;
  x a;
  ccx a,anc_x0,anc_x1;
  x a;
  u1(2*tau) a;
  u1(8*tau) anc_x1;
  x a;
  ccx a,anc_x0,anc_x1;
  x a;
  x c;
  x b;
  ccx b,c,anc_x0;
  x c;
  x b;
  h c;
  h b;
  h a;
}
qreg q[3];
qreg anc[2];
kinetic_q8(0.7) q[0],q[1],q[2],anc[0],anc[1];
