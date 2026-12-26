"""Contract tests for the learning-rate shapes in liquid_lm/optim.py."""

import math
import unittest

import torch

from liquid_lm.optim import LR_SCHEDULE_COSINE, LR_SCHEDULE_WSD, make_scheduler


def curve(schedule, total_steps, warmup_steps=10, min_lr_ratio=0.1, **kwargs):
    """Return ``[lambda(0), ..., lambda(total_steps)]`` for the schedule.

    ``LambdaLR`` applies ``lambda(last_epoch)`` at construction and again on
    every ``step()``, so sampling ``total_steps + 1`` times exposes the exact
    endpoint of the run as well as the value used at each update.
    """
    param = torch.nn.Parameter(torch.zeros(2, 2))
    optimizer = torch.optim.SGD([param], lr=1.0)
    scheduler = make_scheduler(
        optimizer, total_steps, warmup_steps, min_lr_ratio, schedule=schedule, **kwargs
    )
    values = []
    for _ in range(total_steps + 1):
        values.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
    return values


class CosineScheduleTests(unittest.TestCase):
    def test_peak_and_endpoint(self):
        """The shipped shape must still hit 1.0 after warmup and end at the floor."""
        values = curve(LR_SCHEDULE_COSINE, 100)
        self.assertEqual(len(values), 101)
        self.assertAlmostEqual(values[0], 1.0 / 10.0, places=9)
        self.assertAlmostEqual(values[9], 1.0, places=9)
        # The cosine starts at progress 0, so the peak is held for one extra
        # update (the last warmup step and the first post-warmup step).
        self.assertAlmostEqual(values[10], 1.0, places=9)
        self.assertGreater(values[10], values[11])
        self.assertGreater(values[11], values[99])
        self.assertAlmostEqual(values[100], 0.1, places=9)

    def test_default_argument_is_cosine(self):
        param = torch.nn.Parameter(torch.zeros(1))
        scheduler = make_scheduler(torch.optim.SGD([param], lr=1.0), 50, 5, 0.1)
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 1.0 / 5.0, places=9)

    def test_unknown_schedule_is_rejected(self):
        param = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([param], lr=1.0)
        with self.assertRaises(ValueError):
            make_scheduler(optimizer, 10, 0, 0.1, schedule="linear")


class WsdScheduleTests(unittest.TestCase):
    def test_warmup_then_flat_then_sqrt_cooldown(self):
        total, warmup, ratio, floor = 100, 10, 0.2, 0.1
        values = curve(LR_SCHEDULE_WSD, total, warmup, floor, wsd_cooldown_ratio=ratio)
        cooldown = max(1, int(round(ratio * total)))
        start = total - cooldown

        self.assertAlmostEqual(values[0], 1.0 / warmup, places=9)
        self.assertAlmostEqual(values[warmup - 1], 1.0, places=9)
        for step in range(warmup, start):
            with self.subTest(step=step):
                self.assertEqual(values[step], 1.0)

        tail = values[start:]
        self.assertEqual(len(tail), cooldown + 1)
        for left, right in zip(tail, tail[1:]):
            self.assertLess(right, left)
        self.assertAlmostEqual(values[total], floor, places=9)

    def test_cooldown_uses_one_minus_sqrt(self):
        values = curve(LR_SCHEDULE_WSD, 100, 0, 0.0, wsd_cooldown_ratio=0.5)
        start = 50
        self.assertAlmostEqual(values[start], 1.0, places=9)
        for step in (60, 75, 90, 99):
            progress = (step - start) / 50.0
            with self.subTest(step=step):
                self.assertAlmostEqual(values[step], 1.0 - math.sqrt(progress), places=9)

    def test_short_run_still_has_a_cooldown(self):
        """With few updates the window is clamped to at least one step, never zero."""
        values = curve(LR_SCHEDULE_WSD, 3, 1, 0.0, wsd_cooldown_ratio=0.01)
        for left, right in zip(values, values[1:]):
            self.assertGreaterEqual(left, right - 1e-12)
        self.assertAlmostEqual(values[-1], 0.0, places=9)
        self.assertTrue(all(v >= -1e-12 for v in values))

    def test_invalid_cooldown_ratio_is_rejected(self):
        param = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([param], lr=1.0)
        for bad in (0.0, -0.1, 1.5):
            with self.subTest(ratio=bad):
                with self.assertRaises(ValueError):
                    make_scheduler(optimizer, 10, 0, 0.1, schedule="wsd", wsd_cooldown_ratio=bad)

    def test_wsd_rejects_a_stage_split(self):
        """The long-context stage tail and the cooldown window would both own the LR."""
        param = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([param], lr=1.0)
        with self.assertRaises(ValueError):
            make_scheduler(
                optimizer, 100, 0, 0.1, stage_split_step=70,
                schedule="wsd", wsd_cooldown_ratio=0.2,
            )


class TwoPhaseCosineTests(unittest.TestCase):
    def test_stage_split_then_linear_to_floor(self):
        values = curve(LR_SCHEDULE_COSINE, 100, 10, 0.1, stage_split_step=70, stage_lr_ratio=0.3)
        self.assertLess(abs(values[69] - 0.3), 0.01)
        self.assertLess(values[70], values[69])
        self.assertAlmostEqual(values[100], 0.1, places=9)


if __name__ == "__main__":
    unittest.main()
