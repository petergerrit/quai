OPENQASM 2.0;
include "qelib1.inc";
// Delta(27): exp(-i theta Re tr U(g)) on group elements
// group element = ordered product of generators with digits p (pair ph pl: 00, 01, 10 = 0, 1, 2) q (pair qh ql: 00, 01, 10 = 0, 1, 2) r (pair rh rl: 00, 01, 10 = 0, 1, 2); see matrices() in swiftbot/experiments/hopping.py
// ancillas start and end in 0. 0 T, 6 Toffoli, 2 rotations that are not multiples of pi/4
gate trace_delta27(theta) ph,pl,qh,ql,rh,rl,anc_b,anc_k0,anc_p0,anc_e
{
  cx qh,ql;
  cx rh,rl;
  ccx ql,rl,anc_b;
  cx rh,qh;
  cx ql,anc_k0;
  cx rl,anc_k0;
  cx anc_b,anc_k0;
  x anc_k0;
  x ph;
  x pl;
  ccx ph,pl,anc_p0;
  x ph;
  x pl;
  ccx anc_k0,anc_p0,anc_e;
  u1(1.5*theta) anc_k0;
  u1(-4.5*theta) anc_e;
  ccx anc_k0,anc_p0,anc_e;
  x pl;
  x ph;
  ccx ph,pl,anc_p0;
  x pl;
  x ph;
  x anc_k0;
  cx anc_b,anc_k0;
  cx rl,anc_k0;
  cx ql,anc_k0;
  cx rh,qh;
  ccx ql,rl,anc_b;
  cx rh,rl;
  cx qh,ql;
}
qreg q[6];
qreg anc[4];
trace_delta27(0.7) q[0],q[1],q[2],q[3],q[4],q[5],anc[0],anc[1],anc[2],anc[3];
