"""The fused multi-tau formula must match the three-slot reference exactly."""

import unittest

import torch
import torch.nn.functional as F

from liquid_lm.layers import LiquidCell


def reference_tau(cell, tau_raw, mix_w):
    """The three-slot form the fused implementation replaced."""
    raw = tau_raw.view(*tau_raw.shape[:-1], 3, cell.hidden_size)
    fast = F.softplus(raw[..., 0, :] - 2.0) + 0.05
    med = F.softplus(raw[..., 1, :]) + 0.01
    slow = F.softplus(raw[..., 2, :] + 2.0) + 0.001
    w = F.softmax(cell.tau_mix, dim=0) if mix_w is None else mix_w
    return w[0] * fast + w[1] * med + w[2] * slow


class FusedTauTests(unittest.TestCase):
    def test_single_tau_path_is_unchanged(self):
        cell = LiquidCell(input_size=8, hidden_size=8, multi_tau=False)
        raw = torch.randn(4, 8)
        torch.testing.assert_close(
            cell._tau_from_raw(raw, None), F.softplus(raw) + cell.min_tau
        )

    def test_multi_tau_matches_three_slot_reference(self):
        torch.manual_seed(0)
        cell = LiquidCell(input_size=8, hidden_size=8, multi_tau=True)
        for shape in ((4, 24), (4, 7, 24)):
            with self.subTest(shape=shape):
                raw = torch.randn(*shape) * 2.0
                for mix in (None, torch.tensor([0.2, 0.3, 0.5])):
                    torch.testing.assert_close(
                        cell._tau_from_raw(raw, mix),
                        reference_tau(cell, raw, mix),
                        rtol=1e-6,
                        atol=1e-6,
                    )

    def test_chunked_scan_still_reduces_to_the_sequential_step(self):
        # The fused tau is used by both paths; this guards the shared maths.
        torch.manual_seed(1)
        cell = LiquidCell(input_size=8, hidden_size=8, multi_tau=True)
        x = torch.randn(2, 5, 8)
        h0 = torch.zeros(2, 8)
        xp, tx = cell.precompute_x(x)
        fused_w, fused_b = cell.fused_h_weights()
        state = h0
        states = []
        for t in range(x.size(1)):
            state, _, _ = cell._ltc_step(
                state, xp[:, t], tx[:, t], 1.0, fused_w, fused_b, None
            )
            states.append(state)
        expected = torch.stack(states, dim=1)
        actual = cell.forward_sequence_chunked(
            h0, xp, tx, fused_w=fused_w, fused_b=fused_b, chunk_scan=1
        )
        torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-6)

    def test_no_extra_keys_land_in_the_state_dict(self):
        # The shift/offset constants are plain attributes, not buffers, so old
        # checkpoints keep loading without missing/unexpected keys.
        cell = LiquidCell(input_size=8, hidden_size=8, multi_tau=True)
        self.assertNotIn("_tau_shift", cell.state_dict())
        self.assertNotIn("_tau_offset", cell.state_dict())


if __name__ == "__main__":
    unittest.main()
