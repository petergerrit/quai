OPENQASM 2.0;
include "qelib1.inc";
// Sigma(36x3): exp(-i tau H_E) after the published Fourier transform, up to a global phase
// group element = ordered product of generators with digits p (pair ph pl: 00, 01, 10 = 0, 1, 2) q (pair qh ql: 00, 01, 10 = 0, 1, 2) r (pair rh rl: 00, 01, 10 = 0, 1, 2) s t; see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 8 Toffoli, 3 rotations that are not multiples of pi/4
gate phase_sigma36x3(tau) ph,pl,qh,ql,rh,rl,s,t,anc_z,anc_d,anc_b,anc_a
{
  cx pl,s;
  cx ph,t;
  cx ph,pl;
  cx qh,ql;
  cx rh,rl;
  x ql;
  x rl;
  ccx ql,rl,anc_z;
  x s;
  ccx s,pl,anc_a;
  cx anc_a,s;
  ccx s,anc_z,anc_d;
  cx anc_d,anc_a;
  ccx anc_a,t,anc_b;
  cx anc_d,anc_a;
  cx anc_a,anc_b;
  u1(6*tau) anc_b;
  cx anc_a,anc_b;
  u1(-24*tau) anc_b;
  cx anc_d,anc_b;
  u1(18*tau) anc_b;
  cx anc_d,anc_b;
  cx anc_d,anc_a;
  ccx anc_a,t,anc_b;
  cx anc_d,anc_a;
  ccx s,anc_z,anc_d;
  cx anc_a,s;
  ccx s,pl,anc_a;
  x s;
  ccx ql,rl,anc_z;
  x rl;
  x ql;
  cx rh,rl;
  cx qh,ql;
  cx ph,pl;
  cx ph,t;
  cx pl,s;
}
qreg q[8];
qreg anc[4];
phase_sigma36x3(0.7) q[0],q[1],q[2],q[3],q[4],q[5],q[6],q[7],anc[0],anc[1],anc[2],anc[3];
