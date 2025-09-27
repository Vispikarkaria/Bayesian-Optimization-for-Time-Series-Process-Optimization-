from __future__ import annotations
import numpy as np

class FourierSeriesGenerator10:
    """Parametric 10D generator for smooth, bounded time-series profiles.

    Parameters live in [0, 1]^10 and get rescaled to physically meaningful ranges.
    Output is scaled to [min_power, max_power].
    """

    def __init__(self, total_time: float = 400.0, time_step: float = 0.002,
                 min_power: float = 400.0, max_power: float = 700.0) -> None:
        self.total_time = float(total_time)
        self.time_step = float(time_step)
        self.min_power = float(min_power)
        self.max_power = float(max_power)

    @staticmethod
    def _rescale_unit(u, lo, hi):
        return lo + (hi - lo) * np.asarray(u)

    def _unpack_params(self, params):
        p = np.asarray(params).astype(float).ravel()
        assert p.size == 10, "Expected 10 parameters in [0,1]."
        n                 = int(round(self._rescale_unit(p[0], 0, 10)))
        base_freq         = self._rescale_unit(p[1], 0.0, 10.0)
        base_amp          = self._rescale_unit(p[2], 0.0, 10.0)
        base_phase        = self._rescale_unit(p[3], 0.0, 10000.0)
        trend             = self._rescale_unit(p[4], -500.0, 500.0)
        seasonality       = self._rescale_unit(p[5], 0.0, 500.0)
        freq_slope        = self._rescale_unit(p[6], -1.25, 1.25)
        amp_slope         = self._rescale_unit(p[7], -1.25, 1.25)
        phase_slope       = self._rescale_unit(p[8], -1.25, 1.25)
        seasonality_freq  = self._rescale_unit(p[9], -1.0, 1.0)
        return (n, base_freq, base_amp, base_phase, trend, seasonality,
                freq_slope, amp_slope, phase_slope, seasonality_freq)

    def generate(self, params, t=None):
        """Return a power profile for given params in [0,1]^10."""
        if t is None:
            t = np.linspace(0.0, self.total_time, int(self.total_time / self.time_step))
        t = np.asarray(t)
        x = (2.0 * (t - t.min()) / (t.max() - t.min())) - 1.0  # normalize to [-1,1]

        (n, f0, a0, p0, trend, seas, df, da, dp, sf) = self._unpack_params(params)

        y = np.zeros_like(x, dtype=float)
        for k in range(1, max(n, 0) + 1):
            fk = f0 * k + df * x
            ak = a0 / k + da * x
            ph = p0 / k + dp * x
            y += ak * np.sin(2 * np.pi * fk * x + ph)

        if seas != 0.0:
            y += seas * np.sin(2 * np.pi * sf * x)

        y += trend * x

        # scale to [min_power, max_power]
        y_min, y_max = y.min(), y.max()
        if y_max == y_min:
            y_scaled = np.full_like(y, (self.min_power + self.max_power) / 2.0)
        else:
            y_scaled = (y - y_min) / (y_max - y_min)
            y_scaled = self.min_power + y_scaled * (self.max_power - self.min_power)
        return y_scaled
