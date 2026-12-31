import math

from math import exp, sqrt
from math import erfc


def calibrateAnalyticGaussianMechanism(
    epsilon, delta, GS, tol=1.e-12
):
    """
    Reference: Balle and Wang, ICML 2018.
    Improving the Gaussian Mechanism for Differential
    Privacy: Analytical Calibration and Optimal Denoising.

    Returns the standard deviation of calibrated
    Gaussian noise.
    """

    if not (0 < epsilon <= 700 and 0 < delta < 1 and math.isfinite(GS) and GS > 0):
        raise ValueError("Require 0 < epsilon <= 700, 0 < delta < 1 and a positive L2 bound")
    tol = min(tol, delta * 1e-6)

    def Phi(t):
        return 0.5 * erfc(-float(t) / sqrt(2.0))

    def caseA(epsilon, s):
        return (
            Phi(sqrt(epsilon * s))
            - exp(epsilon) * Phi(-sqrt(epsilon * (s + 2.0)))
        )

    def caseB(epsilon, s):
        return (
            Phi(-sqrt(epsilon * s))
            - exp(epsilon) * Phi(-sqrt(epsilon * (s + 2.0)))
        )

    def doubling_trick(predicate_stop, s_inf, s_sup):
        while not predicate_stop(s_sup):
            s_inf = s_sup
            s_sup = 2.0 * s_inf
        return s_inf, s_sup

    def binary_search(
        predicate_stop, predicate_left, s_inf, s_sup
    ):
        s_mid = s_inf + (s_sup - s_inf) / 2.0

        while not predicate_stop(s_mid):
            if s_mid == s_inf or s_mid == s_sup:
                raise ArithmeticError("Calibration did not converge at this precision")
            if predicate_left(s_mid):
                s_sup = s_mid
            else:
                s_inf = s_mid

            s_mid = s_inf + (s_sup - s_inf) / 2.0

        return s_mid

    delta_thr = caseA(epsilon, 0.0)

    if delta == delta_thr:
        alpha = 1.0

    else:
        if delta > delta_thr:

            predicate_stop_DT = (
                lambda s: caseA(epsilon, s) >= delta
            )
            function_s_to_delta = (
                lambda s: caseA(epsilon, s)
            )
            predicate_left_BS = (
                lambda s: function_s_to_delta(s) > delta
            )
            function_s_to_alpha = (
                lambda s: sqrt(1.0 + s / 2.0)
                - sqrt(s / 2.0)
            )

        else:

            predicate_stop_DT = (
                lambda s: caseB(epsilon, s) <= delta
            )
            function_s_to_delta = (
                lambda s: caseB(epsilon, s)
            )
            predicate_left_BS = (
                lambda s: function_s_to_delta(s) < delta
            )
            function_s_to_alpha = (
                lambda s: sqrt(1.0 + s / 2.0)
                + sqrt(s / 2.0)
            )

        predicate_stop_BS = (
            lambda s: abs(
                function_s_to_delta(s) - delta
            ) <= tol
        )

        s_inf, s_sup = doubling_trick(
            predicate_stop_DT, 0.0, 1.0
        )

        s_final = binary_search(
            predicate_stop_BS,
            predicate_left_BS,
            s_inf,
            s_sup
        )

        alpha = function_s_to_alpha(s_final)

    sigma = alpha * GS / sqrt(2.0 * epsilon)

    return sigma


def release_std(args, net):
    if not args.application:
        return 0.0
    choices = (args.std != 0, args.noise_l2_rms is not None, args.sensitivity is not None)
    if sum(choices) != 1:
        raise ValueError("Choose one of --std, --noise_l2_rms or --sensitivity for --application")
    if args.sensitivity is not None:
        if args.epsilon is None or args.delta is None:
            raise ValueError("Analytical calibration requires --epsilon and --delta")
        sigma = calibrateAnalyticGaussianMechanism(args.epsilon, args.delta, args.sensitivity)
    elif args.noise_l2_rms is not None:
        sigma = args.noise_l2_rms / sqrt(sum(p.numel() for p in net.parameters()))
    else:
        sigma = args.std
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("The release standard deviation must be finite and positive")
    return sigma
