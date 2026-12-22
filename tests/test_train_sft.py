import unittest

import torch
from torch.nn import functional as F

from posttrain.train_sft import batches, causal_targets, smoke_ids


class SftTrainingTests(unittest.TestCase):
    def test_shifted_loss_and_gradients_match_full_projection(self):
        labels = torch.tensor([[-100, -100, 1, 2, 3], [-100, 2, 3, -100, -100]])
        index, pos, targets = causal_targets(labels)
        self.assertEqual(pos.tolist(), [1, 2, 3, 0, 1])
        self.assertEqual(targets.tolist(), [1, 2, 3, 2, 3])
        gen = torch.Generator().manual_seed(42)
        hidden = torch.randn((2, 5, 7), generator=gen, requires_grad=True)
        head = torch.randn((7, 11), generator=gen)
        sparse = F.cross_entropy(hidden[index, pos] @ head, targets)
        dense = F.cross_entropy((hidden @ head)[:, :-1].reshape(-1, 11), labels[:, 1:].reshape(-1))
        torch.testing.assert_close(sparse, dense)
        torch.testing.assert_close(torch.autograd.grad(sparse, hidden)[0],
                                   torch.autograd.grad(dense, hidden)[0])

    def test_smoke_and_training_order(self):
        data = [{"input_ids": [1] * (i + 2), "labels": [-100] * (i + 1) + [1]} for i in range(68)]
        data[15]["labels"] = [-100] + [1] * 16
        ids = smoke_ids(data, 42)
        self.assertEqual(len(set(ids)), 16)
        self.assertTrue({15, 67} <= set(ids))
        ids = list(range(len(data)))
        groups = batches(data, ids, 42)
        self.assertEqual(groups, batches(data, ids, 42))
        self.assertNotEqual(groups, batches(data, ids, 43))
        self.assertEqual(sorted(i for group in groups for i in group), ids)
        self.assertTrue(all(len(group) == 4 for group in groups))
        with self.assertRaises(ValueError):
            batches(data, ids[:-1], 42)
