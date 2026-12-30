OPENQASM 2.0;
include "qelib1.inc";
// Delta(54): exp(-i theta Re tr U(g)) on group elements
// group element = ordered product of generators with digits p (pair ph pl: 00, 01, 10 = 0, 1, 2) q (pair qh ql: 00, 01, 10 = 0, 1, 2) r (pair rh rl: 00, 01, 10 = 0, 1, 2) s; see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 10 Toffoli, 3 rotations that are not multiples of pi/4
gate trace_delta54(theta) ph,pl,qh,ql,rh,rl,s,anc_n,anc_k,anc_e,anc_w,anc_m
{
  cx ph,pl;
  cx qh,ql;
  cx rh,rl;
  ccx ql,rl,anc_n;
  cx qh,ph;
  cx rh,ph;
  ccx pl,ph,anc_k;
  x pl;
  cx pl,anc_k;
  ccx anc_n,anc_k,anc_e;
  cx pl,anc_e;
  cx ql,rl;
  cx anc_n,rl;
  x rl;
  x s;
  ccx s,rl,anc_w;
  x s;
  cx s,anc_w;
  ccx anc_e,anc_w,anc_m;
  cx s,anc_w;
  u1(1*theta) s;
  cx s,anc_m;
  u1(-3*theta) anc_m;
  cx s,anc_m;
  cx s,anc_m;
  cx anc_w,anc_m;
  u1(1.5*theta) anc_m;
  cx s,anc_m;
  cx anc_w,anc_m;
  cx s,anc_w;
  ccx anc_e,anc_w,anc_m;
  cx s,anc_w;
  x s;
  ccx s,rl,anc_w;
  x s;
  x rl;
  cx anc_n,rl;
  cx ql,rl;
  cx pl,anc_e;
  ccx anc_n,anc_k,anc_e;
  cx pl,anc_k;
  x pl;
  ccx pl,ph,anc_k;
  cx rh,ph;
  cx qh,ph;
  ccx ql,rl,anc_n;
  cx rh,rl;
  cx qh,ql;
  cx ph,pl;
}
qreg q[7];
qreg anc[5];
trace_delta54(0.7) q[0],q[1],q[2],q[3],q[4],q[5],q[6],anc[0],anc[1],anc[2],anc[3],anc[4];
