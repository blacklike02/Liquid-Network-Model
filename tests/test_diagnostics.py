"""Contract tests for the MQAR / Copy / Parity diagnostic tasks."""

import unittest

import torch

from liquid_lm.diagnostics import (
    IGNORE_INDEX,
    TASKS,
    copy_task,
    make_batch,
    mqar_task,
    parity_task,
)


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class DiagnosticsTaskTests(unittest.TestCase):
    def test_unknown_task_name_is_rejected(self):
        with self.assertRaises(ValueError):
            make_batch("nope", 2, _generator())

    def test_every_registered_task_masks_at_least_one_target(self):
        for name in TASKS:
            batch = make_batch(name, 4, _generator(3))
            self.assertGreater(int((batch.targets != IGNORE_INDEX).sum()), 0, name)
            self.assertEqual(batch.targets.shape, batch.tokens.shape, name)

    def test_targets_are_never_at_the_final_position(self):
        # The last position has no successor, so it can never be supervised.
        for name in TASKS:
            batch = make_batch(name, 4, _generator(5))
            self.assertTrue(bool((batch.targets[:, -1] == IGNORE_INDEX).all()), name)

    def test_targets_always_match_the_next_token(self):
        for name in TASKS:
            batch = make_batch(name, 4, _generator(7))
            mask = (batch.targets != IGNORE_INDEX)[:, :-1]
            self.assertTrue(
                torch.equal(batch.targets[:, :-1][mask], batch.tokens[:, 1:][mask]),
                name,
            )

    def test_copy_targets_repeat_the_source_after_the_separator(self):
        batch = copy_task(3, _generator(11), length=5, n_symbols=4)
        # Vocabulary is symbols plus the separator, so the embedding has to
        # cover the separator token too — this used to be off by one and
        # triggered an out-of-bounds gather.
        self.assertEqual(batch.num_classes, 5)
        self.assertLess(int(batch.tokens.max()), batch.num_classes)
        source = batch.tokens[:, :5]
        self.assertTrue(bool((batch.tokens[:, 5] == 4).all()))
        self.assertTrue(torch.equal(batch.tokens[:, 6:11], source))
        # Positions 5..9 predict the copy; the separator itself is not supervised.
        self.assertTrue(bool((batch.targets[:, 5:10] == source).all()))
        self.assertTrue(bool((batch.targets[:, :5] == IGNORE_INDEX).all()))
        self.assertTrue(bool((batch.targets[:, 10:] == IGNORE_INDEX).all()))

    def test_mqar_queries_are_supervised_on_the_key_only(self):
        batch = mqar_task(2, _generator(13), n_pairs=4, n_queries=2, n_keys=8)
        self.assertEqual(batch.num_classes, 16)
        mask = batch.targets != IGNORE_INDEX
        # Two queries per row, each supervised at the key position.
        self.assertEqual(int(mask.sum()), 2 * 2)
        stored = batch.tokens[:, :8].reshape(2, 4, 2)
        for row in range(2):
            association = {int(k): int(v) for k, v in stored[row]}
            queried = batch.tokens[row, 8:].reshape(2, 2)
            for key, _value in queried:
                self.assertIn(int(key), association)

    def test_parity_target_is_the_running_prefix_xor(self):
        batch = parity_task(2, _generator(17), length=6)
        self.assertEqual(batch.num_classes, 2)
        bits = batch.tokens[:, 0::2]
        expected = torch.cumsum(bits, dim=1) % 2
        # Token layout is bit, parity, bit, parity, ...; the parity after each
        # bit is that bit's running XOR.
        self.assertTrue(torch.equal(batch.tokens[:, 1::2], expected))
        # A bit predicts the parity after the *next* bit, which is supervised
        # because it is already present in the sequence's own parity slot.
        self.assertTrue(bool((batch.targets[:, 0::2] != IGNORE_INDEX).all()))
        self.assertTrue(torch.equal(batch.targets[:, 0::2], expected))

    def test_accuracy_counts_only_supervised_positions(self):
        batch = parity_task(2, _generator(19), length=8)
        perfect = torch.nn.functional.one_hot(
            batch.targets.clamp(min=0), batch.num_classes
        ).float() * 100.0
        self.assertAlmostEqual(batch.accuracy(perfect), 1.0, places=6)
        wrong = perfect.flip(-1) * 100.0
        self.assertLess(batch.accuracy(wrong), 0.05)

    def test_every_token_is_inside_the_declared_class_range(self):
        # A token >= num_classes makes the embedding lookup an out-of-bounds
        # gather, which CUDA reports as a device-side assert far from the cause.
        for name in TASKS:
            batch = make_batch(name, 6, _generator(29))
            self.assertGreaterEqual(int(batch.tokens.min()), 0, name)
            self.assertLess(int(batch.tokens.max()), batch.num_classes, name)
            supervised = batch.targets[batch.targets != IGNORE_INDEX]
            self.assertLess(int(supervised.max()), batch.num_classes, name)

    def test_generation_is_reproducible_for_a_fixed_seed(self):
        first = make_batch("mqar", 2, _generator(23))
        second = make_batch("mqar", 2, _generator(23))
        self.assertTrue(torch.equal(first.tokens, second.tokens))
        self.assertTrue(torch.equal(first.targets, second.targets))

    def test_mqar_rejects_more_queries_than_pairs(self):
        with self.assertRaises(ValueError):
            mqar_task(1, _generator(), n_pairs=2, n_queries=3)

    def test_mqar_rejects_more_pairs_than_keys(self):
        # Keys are sampled without replacement, so more pairs than keys would
        # force a duplicate key bound to two different values.
        with self.assertRaises(ValueError):
            mqar_task(1, _generator(), n_pairs=20, n_keys=16)

    def test_mqar_allows_pairs_equal_to_keys(self):
        batch = mqar_task(2, _generator(41), n_pairs=8, n_queries=2, n_keys=8)
        self.assertEqual(batch.num_classes, 16)
        self.assertLess(int(batch.tokens.max()), batch.num_classes)

    def test_mqar_keys_are_unique_and_queries_unambiguous(self):
        # Every key is bound to exactly one value, so each supervised query
        # target must equal the value stored for that key.
        batch = mqar_task(3, _generator(37), n_pairs=6, n_queries=3, n_keys=12)
        stored = batch.tokens[:, :12].reshape(3, 6, 2)
        mask = batch.targets != IGNORE_INDEX
        for row in range(3):
            association = {int(k): int(v) for k, v in stored[row]}
            self.assertEqual(len(association), 6)
            for pos in range(3):
                key_pos = 12 + 2 * pos
                self.assertTrue(bool(mask[row, key_pos]))
                key = int(batch.tokens[row, key_pos])
                self.assertEqual(int(batch.targets[row, key_pos]), association[key])


if __name__ == "__main__":
    unittest.main()
