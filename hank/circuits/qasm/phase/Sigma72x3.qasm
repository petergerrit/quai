OPENQASM 2.0;
include "qelib1.inc";
// Sigma(72x3): exp(-i tau H_E) after the published Fourier transform, up to a global phase
// group element = ordered product of generators with digits p (pair ph pl: 00, 01, 10 = 0, 1, 2) q (pair qh ql: 00, 01, 10 = 0, 1, 2) r (pair rh rl: 00, 01, 10 = 0, 1, 2) s t u; see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 10 Toffoli, 4 rotations that are not multiples of pi/4
gate phase_sigma72x3(tau) ph,pl,qh,ql,rh,rl,s,t,u,anc_z,anc_d,anc_b,anc_a,anc_t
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
  cx pl,u;
  x t;
  x u;
  ccx t,u,anc_t;
  cx anc_d,anc_a;
  ccx anc_a,anc_t,anc_b;
  cx anc_d,anc_a;
  u1(-12*tau) anc_a;
  cx anc_a,anc_b;
  u1(6*tau) anc_b;
  cx anc_a,anc_b;
  u1(48*tau) anc_b;
  cx anc_d,anc_b;
  u1(-18*tau) anc_b;
  cx anc_d,anc_b;
  cx anc_d,anc_a;
  ccx anc_a,anc_t,anc_b;
  cx anc_d,anc_a;
  ccx t,u,anc_t;
  x u;
  x t;
  cx pl,u;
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
qreg q[9];
qreg anc[5];
phase_sigma72x3(0.7) q[0],q[1],q[2],q[3],q[4],q[5],q[6],q[7],q[8],anc[0],anc[1],anc[2],anc[3],anc[4];
