from types import SimpleNamespace
import unittest

import numpy as np

from r2s_newton.contact_transfer import FIELDS, reorder


class Buffer:
    def __init__(self, array):
        self.data = np.array(array)

    def numpy(self):
        return self.data.copy()

    def assign(self, values):
        self.data[:] = values


class ContactTransferTest(unittest.TestCase):
    def test_compacted_contact_properties_and_lookup_stay_together(self):
        mapping = Buffer([2, -1, 0, 1, -1])
        arrays = {name: Buffer(np.arange(15).reshape(5,3) + i*100) for i,name in enumerate(FIELDS)}
        expected = {name: b.numpy()[[2,0,1,3,4]] for name,b in arrays.items()}
        contacts = SimpleNamespace(**arrays)
        self.assertTrue(reorder(contacts, mapping, 3))
        np.testing.assert_array_equal(mapping.data, [0,-1,1,2,-1])
        for name in FIELDS:
            np.testing.assert_array_equal(arrays[name].data, expected[name])
        self.assertFalse(reorder(contacts, mapping, 3))
        with self.assertRaisesRegex(RuntimeError, "bijection"):
            reorder(contacts, Buffer([0,0,2]), 3)
