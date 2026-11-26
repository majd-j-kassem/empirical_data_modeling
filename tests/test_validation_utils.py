import unittest
import numpy as np
import pandas as pd
from validation_utils import split_training_orders, order_view, order_calibration_test


def ece(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    return sum((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean())
               for b in range(10) if (bins == b).any())


class ValidationTests(unittest.TestCase):
    def test_orders_never_cross_training_boundary(self):
        frame = pd.DataFrame({'Order Id': np.repeat(np.arange(100), 3),
                              'y': np.repeat(np.arange(100) % 2, 3)})
        a, b = split_training_orders(frame, 'y')
        self.assertFalse(set(frame.iloc[a]['Order Id']) & set(frame.iloc[b]['Order Id']))
        self.assertEqual(len(a) + len(b), len(frame))
        np.testing.assert_array_equal(a, split_training_orders(frame, 'y')[0])

    def test_duplicate_items_do_not_change_order_test(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.2, 0.7, 0.3, 0.9])
        groups = np.arange(4)
        expected = order_calibration_test(y, p, groups, ece, n_sim=50)
        counts = np.array([1, 8, 3, 10])
        actual = order_calibration_test(np.repeat(y, counts), np.repeat(p, counts),
                                        np.repeat(groups, counts), ece, n_sim=50)
        np.testing.assert_allclose(expected, actual)

    def test_order_means_and_inconsistent_labels(self):
        result = order_view([1, 1, 0], [0.6, 0.8, 0.2], [9, 9, 10])
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result.loc[9, 'p'], 0.7)
        with self.assertRaises(ValueError):
            order_view([0, 1], [0.5, 0.5], [9, 9])


if __name__ == '__main__':
    unittest.main()
