OPENQASM 2.0;
include "qelib1.inc";
// BT: exp(-i theta Re tr U(g))
// group element = ordered product of generators with digits a b c d (pair dh dl: 00, 01, 10 = 0, 1, 2); see matrices() in swiftbot/experiments/hopping.py
// ancillas start and end in 0. 0 T, 8 Toffoli, 3 rotations that are not multiples of pi/4
gate trace_bt(theta) a,b,c,dh,dl,anc_h0,anc_h1
{
  cx b,c;
  cx b,c;
  ccx b,c,anc_h0;
  cx b,c;
  cx anc_h0,c;
  cx anc_h0,a;
  ccx dl,c,anc_h1;
  cx anc_h1,a;
  cx dh,a;
  cx dl,a;
  u1(3*theta) a;
  cx dl,a;
  cx dh,a;
  u1(-1*theta) a;
  cx dh,dl;
  cx dl,a;
  x dl;
  x c;
  x dl;
  x dl;
  x c;
  x dl;
  cx dl,a;
  cx dh,dl;
  ccx dl,c,anc_h1;
  cx dl,dh;
  x dh;
  x c;
  ccx dh,c,anc_h1;
  x c;
  x dh;
  cx dl,dh;
  cx a,anc_h1;
  cx dh,anc_h1;
  cx dl,anc_h1;
  u1(-2*theta) anc_h1;
  cx dl,anc_h1;
  cx dh,anc_h1;
  cx a,anc_h1;
  cx dl,dh;
  x dh;
  x c;
  ccx dh,c,anc_h1;
  x c;
  x dh;
  cx dl,dh;
  ccx dl,c,anc_h1;
  cx anc_h1,a;
  ccx dl,c,anc_h1;
  cx anc_h0,a;
  cx anc_h0,c;
  cx b,c;
  ccx b,c,anc_h0;
}
qreg q[5];
qreg anc[2];
trace_bt(0.7) q[0],q[1],q[2],q[3],q[4],anc[0],anc[1];
