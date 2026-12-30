OPENQASM 2.0;
include "qelib1.inc";
// Q8: exp(-i theta Re tr U(g)) on group elements
// group element = ordered product of generators with digits a b c; see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 2 Toffoli, 2 rotations that are not multiples of pi/4
gate trace_q8(theta) a,b,c,anc_o
{
  x b;
  x c;
  ccx b,c,anc_o;
  u1(2*theta) a;
  cx a,anc_o;
  u1(-2*theta) anc_o;
  cx a,anc_o;
  ccx b,c,anc_o;
  x c;
  x b;
}
qreg q[3];
qreg anc[1];
trace_q8(0.7) q[0],q[1],q[2],anc[0];
