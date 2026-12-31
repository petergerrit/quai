import numpy as np

from swiftbot.experiments import clifford_t_limit as c


def test_steps():
    d = {j: c.step(j) for j in (4, 6, 13, 34, 144, 387)}
    assert abs(d[4] - 1 / 6) < 1e-10 and abs(d[6] - 3 / 4) < 1e-10
    assert abs(d[34] - 0.940617) < 1e-6 and abs(d[387] - 0.942727) < 1e-6 and max(d.values()) < c.LIMIT
    assert abs(np.log(24) / -np.log(d[387]) - 53.88) < 0.01
