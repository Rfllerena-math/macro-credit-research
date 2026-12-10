import unittest

import numpy as np

from credit_wavelet_analysis import morlet_cwt, wavelet_coherence


class WaveletAnalysisTests(unittest.TestCase):
    def test_morlet_transform_returns_period_by_time_coefficients(self):
        values = np.sin(np.arange(128) * 2 * np.pi / 16)
        periods = np.array([8.0, 16.0, 32.0])

        coefficients, scales = morlet_cwt(values, periods)

        self.assertEqual(coefficients.shape, (3, 128))
        self.assertEqual(scales.shape, periods.shape)
        self.assertTrue(np.all(scales > 0))

    def test_identical_series_have_unit_coherence_and_zero_phase_inside_coi(self):
        time = np.arange(128)
        values = np.sin(2 * np.pi * time / 16) + 0.2 * np.sin(2 * np.pi * time / 32)
        coherence, phase, _ = wavelet_coherence(
            values, values, np.array([8.0, 16.0, 32.0])
        )

        self.assertAlmostEqual(coherence[1, 64], 1.0, places=12)
        self.assertAlmostEqual(phase[1, 64], 0.0, places=12)

    def test_cone_of_influence_masks_edge_periods(self):
        time = np.arange(128)
        values = np.sin(2 * np.pi * time / 16)
        coherence, phase, _ = wavelet_coherence(
            values, np.cos(2 * np.pi * time / 16), np.array([8.0, 32.0])
        )

        self.assertTrue(np.isnan(coherence[0, 0]))
        self.assertTrue(np.isnan(phase[1, 0]))
        self.assertTrue(np.isfinite(coherence[:, 64]).all())

    def test_morlet_transform_rejects_nonfinite_periods(self):
        with self.assertRaisesRegex(ValueError, "positive finite"):
            morlet_cwt(np.arange(16, dtype=float), np.array([4.0, np.nan]))


if __name__ == "__main__":
    unittest.main()
