OPENQASM 2.0;
include "qelib1.inc";
// Delta(54): exp(-i tau H_E) after the published Fourier transform, up to a global phase
// group element = ordered product of generators with digits p (pair ph pl: 00, 01, 10 = 0, 1, 2) q (pair qh ql: 00, 01, 10 = 0, 1, 2) r (pair rh rl: 00, 01, 10 = 0, 1, 2) s; see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 6 Toffoli, 3 rotations that are not multiples of pi/4
gate phase_delta54(tau) ph,pl,qh,ql,rh,rl,s,anc_z,anc_d,anc_b
{
  cx pl,s;
  cx ph,pl;
  cx qh,ql;
  cx rh,rl;
  x ql;
  x rl;
  ccx ql,rl,anc_z;
  x pl;
  ccx pl,anc_z,anc_d;
  x pl;
  cx anc_d,pl;
  ccx pl,s,anc_b;
  cx anc_d,pl;
  cx pl,anc_b;
  u1(3*tau) anc_b;
  cx pl,anc_b;
  u1(-21*tau) anc_b;
  cx anc_d,anc_b;
  u1(18*tau) anc_b;
  cx anc_d,anc_b;
  cx anc_d,pl;
  ccx pl,s,anc_b;
  cx anc_d,pl;
  x pl;
  ccx pl,anc_z,anc_d;
  x pl;
  ccx ql,rl,anc_z;
  x rl;
  x ql;
  cx rh,rl;
  cx qh,ql;
  cx ph,pl;
  cx pl,s;
}
qreg q[7];
qreg anc[3];
phase_delta54(0.7) q[0],q[1],q[2],q[3],q[4],q[5],q[6],anc[0],anc[1],anc[2];
