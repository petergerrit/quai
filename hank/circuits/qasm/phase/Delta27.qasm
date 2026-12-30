OPENQASM 2.0;
include "qelib1.inc";
// Delta(27): exp(-i tau H_E) after the published Fourier transform, up to a global phase
// group element = ordered product of generators with digits p (pair ph pl: 00, 01, 10 = 0, 1, 2) q (pair qh ql: 00, 01, 10 = 0, 1, 2) r (pair rh rl: 00, 01, 10 = 0, 1, 2); see swiftbot/experiments/hopping.py for the matrices
// ancillas start and end in 0. 0 T, 4 Toffoli, 2 rotations that are not multiples of pi/4
gate phase_delta27(tau) ph,pl,qh,ql,rh,rl,anc_z,anc_d
{
  cx ph,pl;
  cx qh,ql;
  cx rh,rl;
  x ql;
  x rl;
  ccx ql,rl,anc_z;
  x pl;
  ccx pl,anc_z,anc_d;
  x pl;
  u1(3*tau) pl;
  u1(27*tau) anc_d;
  x pl;
  ccx pl,anc_z,anc_d;
  x pl;
  ccx ql,rl,anc_z;
  x rl;
  x ql;
  cx rh,rl;
  cx qh,ql;
  cx ph,pl;
}
qreg q[6];
qreg anc[2];
phase_delta27(0.7) q[0],q[1],q[2],q[3],q[4],q[5],anc[0],anc[1];
