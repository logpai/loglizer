import unittest

import numpy as np
from scipy.special import expit

from loglizer.preprocessing import FeatureExtractor


class SigmoidNormalizationTest(unittest.TestCase):
    def test_dense_counts_are_not_truncated(self):
        sequences = np.array([['A', 'A', 'B'], ['A', 'B', 'B']])
        extractor = FeatureExtractor()
        train = extractor.fit_transform(sequences, normalization='sigmoid')
        expected = expit([[2, 1], [1, 2]])
        np.testing.assert_allclose(train, expected)
        np.testing.assert_allclose(extractor.transform(sequences), expected)

    def test_missing_events_remain_zero(self):
        extractor = FeatureExtractor()
        extractor.fit_transform(np.array([['A', 'B']]), normalization='sigmoid')
        result = extractor.transform(np.array([['A', 'A'], ['B', 'B']]))
        np.testing.assert_allclose(result, [[expit(2), 0], [0, expit(2)]])

    def test_integer_counts_without_normalization(self):
        extractor = FeatureExtractor()
        counts = extractor.fit_transform(np.array([['A', 'B']]))
        np.testing.assert_array_equal(counts, [[1, 1]])
        self.assertTrue(np.issubdtype(counts.dtype, np.integer))
