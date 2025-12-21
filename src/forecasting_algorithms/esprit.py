# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import numpy as np
import networkx as nx

class ESPRIT:
    """
    Class to fit and extrapolate timeseries using ESPRIT algorithm.

    !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    Currently, ignore_damping = True by default, as we are using a simplified
    signal model.

    Args:
        svd_cutoff_fraction: specifies the fraction of the total sum of singular
            values (of the underlying Hankel matrix) that can be discarded by
            removing the smallest ones. This parameter directly influences the
            method's predictability (through enforced sparsity) and its
            robustness to noise.
        ignore_damping: if a mode's amplitude varies over time due to a real
            exponential damping factor ``exp(factor*t)``, this flag enables
            user to ignore that effect by setting the factor to zero -
            effectively assuming constant amplitude over time.
        silent: flag disables/enables printing of internal information.
    """

    def __init__(
        self,
        svd_cutoff_fraction: float = 0.01,
        ignore_damping: bool = True,
        silent: bool = True,
    ):
        assert isinstance(svd_cutoff_fraction, float)
        assert 0 <= svd_cutoff_fraction <= 1
        assert isinstance(ignore_damping, bool)
        assert ignore_damping, "supposed to be equal True for now"
        assert isinstance(silent, bool)

        self._svd_cutoff_fraction = svd_cutoff_fraction
        self._ignore_damping = ignore_damping
        self._silent = silent
        self._dt = float(1)  # time-step selected elsewhere by assumption

    @staticmethod
    def _is_1d_float_array(x: np.ndarray) -> bool:
        """
        Checks the variable is of type '1D array of floats'.
        """
        return (
            isinstance(x, np.ndarray)
            and x.ndim == 1
            and x.dtype in (float, np.float32, np.float64)
        )

    @staticmethod
    def _build_hankel(signal: np.ndarray) -> np.ndarray:
        """
        Constructs Hankel matrix from in the 1D signal.
        """
        N = len(signal) - 1
        M = int(N // 2)  # this makes matrix nearly square-shaped
        assert N >= 3 and M >= 3
        return np.column_stack([signal[i : i + M] for i in range(N - M + 1)])

    @staticmethod
    def _effective_rank(singular_vals: np.ndarray, cutoff_fraction: float):
        """
        Estimates the rank of data matrix from a list of singular values.
        Returns the minimal number of largest singular values whose cumulative
        sum is greater than or equal to (1 - cutoff_fraction) times the
        total sum of all singular values.
        Assumes the singular values are pre-sorted in descending order.
        """
        assert ESPRIT._is_1d_float_array(singular_vals)
        assert np.allclose(singular_vals, np.sort(singular_vals)[::-1])

        # We do not accept singular values below "value threshold".
        eps = float(np.sqrt(np.finfo(float).eps))
        max_val = float(np.max(singular_vals))
        val_thr = eps * max_val

        # The accepted singular values must capture the majority of
        # the spectrum's energy.
        total = np.sum(singular_vals)
        sum_thr = (1.0 - cutoff_fraction) * total

        cumsum = np.cumsum(singular_vals)
        for i, sv in enumerate(singular_vals):
            if sv < val_thr:  # drop very small singular values
                return int(max(i, 1))
            if cumsum[i] >= sum_thr:
                return int(i + 1)

        return len(singular_vals)

    @staticmethod
    def _esprit(
        *,
        signal: np.ndarray,
        cutoff_fraction: float = 0.99,
        ignore_damping: bool,
        silent: bool = True,
    ) -> np.ndarray:
        """
        Perform 1D ESPRIT on the input 1D real signal.
        Args:
            signal: timeseries values as a 1D real array.
            cutoff_fraction: if rank is set to None, we retain harmonics that
                             absorb this fraction of the spectrum energy.
            silent: flag disables/enables printing of internal information.
        Returns:
            estimated modes (or poles) corresponding to constituent harmonics.



            estimated mode frequencies of constituent harmonics, sorted is
            ascending order.
        """
        assert ESPRIT._is_1d_float_array(signal)
        assert len(signal) > 1
        assert isinstance(cutoff_fraction, float)
        assert 0.0 <= cutoff_fraction <= 0.5
        assert isinstance(silent, bool)

        H = ESPRIT._build_hankel(signal)
        U, S, _ = np.linalg.svd(H, full_matrices=False)
        rank = ESPRIT._effective_rank(S, cutoff_fraction)
        U = U[:, :rank]

        U1, U2 = U[:-1, :], U[1:, :]
        Z = np.linalg.pinv(U1) @ U2
        eigvals = np.linalg.eigvals(Z)
        if ignore_damping:
            eigvals = np.exp(1j * np.angle(eigvals))  # make |z_k| = 1

        if not silent:
            freqs = np.angle(eigvals) / (2 * np.pi)
            idx = np.argsort(np.abs(freqs))
            print(">>> Rank:", rank)
            print(">>> Singular values:\n", S[:rank].round(6))
            print(">>> Estimated modes z_k:\n", eigvals[idx].round(6))
            print(">>> ln(z_k) / dt:\n", np.log(eigvals[idx]).round(6))  # dt=1
            print(">>> Mode modules |z_k|:\n", np.abs(eigvals[idx]).round(6))
            print(">>> Frequencies:\n", freqs[idx].round(6))

        return eigvals

    @staticmethod
    def _get_stable_poles(input_poles: np.ndarray, silent: bool) -> np.ndarray:
        """
        Pole (mode) = exp((sigma + i * 2pi * f) * dt), where dt=1 by assumption.
        Note, we operate on real signals, therefore, poles always appear
        in conjugate pairs. However, some poles may not have a pair because of
        truncation. We solve graph matching problem to find the best coupling
        with zero cost, ideally.
        """
        # w_k = arg(z_k) / dt; f_k = w_k / (2 * pi); dt = 1 !!!
        frequencies = np.angle(input_poles) / (2 * np.pi)

        # Sort frequencies by their absolute values. Last "key" is the primary!
        idx = np.lexsort((frequencies, np.abs(frequencies)))
        freqs = frequencies[idx]
        poles = input_poles[idx]

        if not silent:
            print("!!!> Sorted |frequencies|:\n", freqs, "\n")
            print("!!!> Sorted poles:\n", poles, "\n")

        ZERO_THR = 1e-5  # FIXME: better threshold
        stable_poles: list[complex] = []

        # Replace all poles, whose frequencies are close to zero, by at most
        # one pole (mode) with exactly zero frequency.
        # FIXME: setting pole to 1 will not work when damping is allowed.
        offset = 0
        while offset < len(freqs) and abs(freqs[offset]) < ZERO_THR:
            if len(stable_poles) == 0:
                stable_poles.append(complex(1))
            offset += 1

        # Exclude (near) zero frequencies from the further consideration.
        freqs = freqs[offset:]
        poles = poles[offset:]
        if len(freqs) < 2:
            return np.array(stable_poles)  # no more pairs of conjugate poles

        # Do coupling of conjugate poles of a real signal.
        # Add only adjacent edges (i, i+1); each edge added exactly once.
        # Maximize sum of (-distance) <==> minimize sum of distance.
        G = nx.Graph()
        for i in range(len(poles) - 1):
            j = i + 1
            weight = -abs(poles[j].conj() - poles[i])  # 'distance'
            G.add_edge(i, j, weight=weight)

        # Max-cardinality, max-weight (with negative weights) ==>
        # min-cost max matching.
        matching = nx.algorithms.matching.max_weight_matching(
            G, maxcardinality=True, weight="weight"
        )

        pairs = sorted((min(u, v), max(u, v)) for u, v in matching)
        for i, j in matching:
            stable_poles.append(poles[i])
            stable_poles.append(poles[j])

        if not silent:
            total_cost = sum(abs(poles[j].conj() - poles[i]) for i, j in pairs)
            print(f"Conjugate poles coupling cost: {total_cost:.6f}")
            print(f"Stable poles (#poles = {len(stable_poles)}):")
            for s in np.array(stable_poles).round(6):
                print(s)
            print()

        return np.array(stable_poles)

    def run(
        self, signal: np.ndarray, **kwargs
    ) -> dict[float, dict[str, float]]:
        """
        Computes the frequencies, amplitudes, and phases of the constituent
        harmonics in a sparse signal. Sparsity here refers to the case where
        the number of harmonics is much smaller than the number of signal
        samples - that is, only a few harmonics are present.
        Signal model:
            x(t) = sum_k a_k * cos(2 * pi * f_k * t + p_k),
        where a_k, f_k, p_k are amplitudes, frequencies and phases respectively.
        Args:
            signal: input real signal; assuming time-step dt = 1.
            kwargs: added for interface compatibility.
        Returns:
            A dictionary:
                {
                  frequency: {
                    "amplitude_magnitude": float,
                    "phase": float  # radians
                  },
                  ...
                }
        """
        assert self._is_1d_float_array(signal)
        assert isinstance(kwargs, dict) or (kwargs is None)

        try:
            poles = self._esprit(
                signal=signal,
                cutoff_fraction=self._svd_cutoff_fraction,
                ignore_damping=self._ignore_damping,
                silent=self._silent,
            )
            stable_poles = self._get_stable_poles(poles, self._silent)

            dt = float(self._dt)
            times = np.arange(len(signal), dtype=float)  # dt = 1 !!!
            vandermonde = np.exp(np.outer(times, np.log(stable_poles)))
            amplitudes = np.linalg.lstsq(vandermonde, signal)[0]
            assert isinstance(amplitudes, np.ndarray)

            phases = np.angle(amplitudes)
            magnitudes = np.abs(amplitudes)
            sigmas = np.real(np.log(stable_poles) / dt)
            freqs = np.imag(np.log(stable_poles) / (2 * np.pi * dt))
            assert not self._ignore_damping or np.allclose(sigmas, 0)

            omega = {
                float(f): {"amplitude_magnitude": float(m), "phase": float(p)}
                for f, m, p in zip(freqs, magnitudes, phases)
            }
            return dict(sorted(omega.items()))  # sorted by frequencies

        except np.linalg.LinAlgError as ex:
            print("WARNING: Esprit failed:", str(ex))
            return dict({})


def predict_signal(num_samples: int, omega: dict) -> np.ndarray:
    """
    Predicts the signal given estimated frequencies and their amplitudes.
    """
    assert isinstance(num_samples, int) and num_samples > 0
    assert isinstance(omega, dict)

    times = np.arange(num_samples, dtype=float)
    pred_signal = np.zeros(num_samples)
    for w in omega:
        pred_signal += omega[w]["amplitude_magnitude"] * np.cos(
            2 * np.pi * float(w) * times + omega[w]["phase"]
        )

    return pred_signal


def _brief_test():
    """
    Simple sanity test.
    """
    import matplotlib.pyplot as plt

    np.random.seed(575757)
    t = np.arange(200, dtype=float)
    print("#Samples:", len(t))
    signal = np.zeros(len(t))
    signal += 0.1 * np.ones(len(t))
    signal += 1.2 * np.cos(2 * np.pi * 0.17 * t + 0.3)
    signal += 0.7 * np.cos(2 * np.pi * 0.07 * t - 0.6)
    signal += 0.3 * np.cos(2 * np.pi * 0.23 * t - 0.1)
    signal += 0.03 * np.random.randn(len(t))

    algo = Esprit(svd_cutoff_fraction=0.05, silent=False)
    omega = algo.run(signal)
    pred = predict_signal(len(t), omega)

    plt.figure(1, figsize=(20, 5))
    plt.plot(t, signal, lw=3)
    plt.plot(t, pred, lw=1)
    plt.show()
    plt.close()


if __name__ == "__main__":
    _brief_test()
