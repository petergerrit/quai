OPENQASM 2.0;
include "qelib1.inc";
// BT: exp(-i theta Re tr U(g)) on group elements
// group element = ordered product of generators with digits a b c d (pair dh dl: 00, 01, 10 = 0, 1, 2); see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 6 Toffoli, 3 rotations that are not multiples of pi/4
gate trace_bt(theta) a,b,c,dh,dl,anc_n,anc_m,anc_w
{
  ccx b,c,anc_n;
  cx b,c;
  cx anc_n,c;
  cx anc_n,a;
  ccx dl,c,anc_m;
  cx anc_m,a;
  cx dh,dl;
  cx dl,a;
  x dl;
  x c;
  ccx dl,c,anc_w;
  x dl;
  u1(3*theta) a;
  cx a,anc_w;
  u1(-2*theta) anc_w;
  cx a,anc_w;
  cx a,dl;
  u1(-1*theta) dl;
  cx a,dl;
  x dl;
  ccx dl,c,anc_w;
  x c;
  x dl;
  cx dl,a;
  cx dh,dl;
  cx anc_m,a;
  ccx dl,c,anc_m;
  cx anc_n,a;
  cx anc_n,c;
  cx b,c;
  ccx b,c,anc_n;
}
qreg q[5];
qreg anc[3];
trace_bt(0.7) q[0],q[1],q[2],q[3],q[4],anc[0],anc[1],anc[2];
