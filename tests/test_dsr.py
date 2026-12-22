import math

from experiments.dsr import deflated_sharpe, expected_max_sharpe


def test_expected_max_of_48_standard_normals():
    # Known value: E[max of 48 N(0,1)] ~ 2.26 by the Bailey-LdP approximation
    # (0.4228 * 2.0371 + 0.5772 * 2.4263 = 0.8613 + 1.4005 = 2.2618)
    assert math.isclose(expected_max_sharpe(48, 1.0), 2.2618, abs_tol=2e-3)


def test_dsr_hand_example():
    # SR=0.30, N=48, V=0.01 -> SR0=0.22618 ; T=127, normal moments
    # z = (0.30-0.22618)*sqrt(126)/sqrt(1+0.5*0.09) = 0.8105 ; Phi(0.8105) = 0.7912
    r = deflated_sharpe(0.30, 48, 0.01, 127, skew=0.0, kurt=3.0)
    assert math.isclose(r["sr0"], 0.22618, abs_tol=3e-4)
    assert math.isclose(r["z"], 0.8105, abs_tol=2e-3)
    assert math.isclose(r["dsr"], 0.7912, abs_tol=2e-3)


def test_dsr_single_trial_is_psr():
    # N=1 -> SR0=0 -> PSR(0); SR=0.3,T=127 -> z=0.3*sqrt(126)/sqrt(1.045)=3.294
    r = deflated_sharpe(0.30, 1, 0.01, 127, 0.0, 3.0)
    assert r["sr0"] == 0.0 and r["dsr"] > 0.999
