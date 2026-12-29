import os
import tempfile
import unittest

import numpy as np

from loglizer.dataloader import load_HDFS, _split_data


class UniformSplitTests(unittest.TestCase):
    def test_fixed_width_sessions_keep_their_labels(self):
        for labels in ([0, 1, 0, 1], [1, 0, 0, 1, 0, 0]):
            with self.subTest(labels=labels), tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, 'sessions.npz')
                sessions = np.arange(2 * len(labels)).reshape(-1, 2)
                np.savez(path, x_data=sessions, y_data=labels)

                train, test = load_HDFS(path, train_ratio=0.5, split_type='uniform')

                for rows, targets in (train, test):
                    self.assertEqual(rows.shape, (len(labels) // 2, 2))
                    self.assertEqual(len(rows), len(targets))
                    self.assertEqual(sum(targets), 1)
                pairs = [(tuple(row), label) for rows, targets in (train, test)
                         for row, label in zip(rows, targets)]
                self.assertCountEqual(pairs, list(zip(map(tuple, sessions), labels)))

    def test_ragged_sessions_remain_one_dimensional(self):
        sessions = np.array([['a'], ['b', 'c'], ['d'], ['e', 'f']], dtype=object)
        labels = np.array([0, 1, 0, 1])

        train, test = _split_data(sessions, labels, 0.5, 'uniform')

        for rows, targets in (train, test):
            self.assertEqual(rows.shape, (2,))
            self.assertEqual([len(row) - 1 for row in rows], list(targets))
