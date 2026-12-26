"""Synthetic diagnostic tasks for recurrent cells: MQAR, Copy and Parity.

These are the protocols the master dossier requires before any architecture
claim (sections 4.1, 6.4 E4 and the benchmark list in section 8). They are
deliberately tiny, deterministic and free of any model code: a task returns
tokens plus per-position targets, so a harness only needs an embedding, a
recurrent cell and a readout.

Every task is *next-token* prediction, so the loss and the accuracy measure the
same thing the model actually predicts. Positions where the target is not
defined are ``IGNORE_INDEX`` (-100), which is ``cross_entropy``'s default
ignore index.

Vocabulary layout is fixed per task and returned as ``TaskBatch.num_classes``:

* ``mqar`` — ``0 .. n_keys-1`` are keys, ``n_keys .. 2*n_keys-1`` are values.
* ``copy`` — ``0 .. n_symbols-1`` are symbols, ``n_symbols`` is the separator.
* ``parity`` — ``0``/``1`` are bits, and the targets are bits too.

Nothing in this module is imported by training. It exists so a proposed cell can
be measured instead of argued about, per the project rule that new architectures
are evaluated outside the shipped model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import torch

__all__ = [
    "IGNORE_INDEX",
    "TASKS",
    "TaskBatch",
    "copy_task",
    "make_batch",
    "mqar_task",
    "parity_task",
]

IGNORE_INDEX = -100


@dataclass
class TaskBatch:
    """Tokens to feed the model plus the masked next-token targets.

    ``tokens`` and ``targets`` are both ``(B, T)``. ``targets`` holds
    ``IGNORE_INDEX`` at unsupervised positions.
    """

    tokens: torch.Tensor
    targets: torch.Tensor
    num_classes: int
    name: str

    def accuracy(self, logits: torch.Tensor) -> float:
        """Fraction of supervised positions whose argmax equals the target."""
        mask = self.targets != IGNORE_INDEX
        if not bool(mask.any()):
            return 0.0
        predicted = logits.argmax(dim=-1)
        correct = (predicted == self.targets) & mask
        return correct.sum().item() / mask.sum().item()

    def loss_inputs(self):
        """``(flattened_logits_ready_targets, num_supervised)`` for cross entropy."""
        mask = self.targets != IGNORE_INDEX
        return self.targets[mask], int(mask.sum().item())


def _shift_targets(tokens: torch.Tensor, supervise: torch.Tensor) -> torch.Tensor:
    """Next-token targets: predict ``tokens[:, i+1]`` at position ``i``.

    ``supervise[i]`` marks positions allowed to carry a target; the final
    position can never be supervised because it has no successor.
    """
    targets = torch.full_like(tokens, IGNORE_INDEX)
    targets[:, :-1] = torch.where(supervise[:, :-1], tokens[:, 1:], IGNORE_INDEX)
    return targets


def mqar_task(
    batch: int,
    generator: torch.Generator,
    n_pairs: int = 8,
    n_queries: int = 4,
    n_keys: int = 16,
) -> TaskBatch:
    """Multi-query associative recall: store key/value pairs, then query some keys.

    Each query is a key followed by its stored value, and only the position of
    the query key is supervised (it must predict the value). Pairs and queries
    are therefore indistinguishable from the model's side — the only signal is
    which value was bound to which key. Keys are drawn without replacement
    within a row, so every query has exactly one correct value.
    """
    if not 1 <= n_queries <= n_pairs:
        raise ValueError("n_queries must be in [1, n_pairs]")
    if n_pairs > n_keys:
        raise ValueError(
            "n_pairs must be <= n_keys: keys are sampled without replacement, "
            "so each key is bound to exactly one value"
        )
    num_classes = 2 * n_keys
    # Unique keys per row: a duplicated key would bind two different values and
    # make the supervised query target ambiguous.
    keys = torch.empty(batch, n_pairs, dtype=torch.long)
    for row in range(batch):
        keys[row] = torch.randperm(n_keys, generator=generator)[:n_pairs]
    # A pair's value must not be recoverable from the key alone, so values are
    # drawn independently and permuted per row.
    values = torch.empty(batch, n_pairs, dtype=torch.long)
    for row in range(batch):
        values[row] = torch.randperm(n_pairs, generator=generator)[:n_pairs]
    value_tokens = n_keys + values

    stored = torch.stack([keys, value_tokens], dim=2).reshape(batch, 2 * n_pairs)

    # Each row queries a distinct random subset, so the query block is built per
    # row rather than by indexing.
    query_tokens = torch.empty(batch, 2 * n_queries, dtype=torch.long)
    query_mask = torch.zeros(batch, 2 * n_queries, dtype=torch.bool)
    for row in range(batch):
        order = torch.randperm(n_pairs, generator=generator)[:n_queries]
        query_tokens[row] = torch.stack(
            [keys[row, order], value_tokens[row, order]], dim=1
        ).reshape(-1)
        query_mask[row, 0::2] = True

    tokens = torch.cat([stored, query_tokens], dim=1)
    supervise = torch.cat(
        [torch.zeros(batch, 2 * n_pairs, dtype=torch.bool), query_mask], dim=1
    )
    return TaskBatch(tokens, _shift_targets(tokens, supervise), num_classes, "mqar")


def copy_task(
    batch: int,
    generator: torch.Generator,
    length: int = 16,
    n_symbols: int = 8,
) -> TaskBatch:
    """Copy: repeat a random symbol string after a separator token.

    The vocabulary is ``n_symbols + 1``: symbols plus the separator.
    """
    separator = n_symbols
    source = torch.randint(0, n_symbols, (batch, length), generator=generator)
    tokens = torch.cat(
        [source, torch.full((batch, 1), separator, dtype=torch.long), source], dim=1
    )
    supervise = torch.zeros_like(tokens, dtype=torch.bool)
    # The first copied symbol is predicted from the separator, which carries no
    # information, so it is supervised only to keep the target count uniform.
    supervise[:, length : length + length] = True
    return TaskBatch(
        tokens, _shift_targets(tokens, supervise), n_symbols + 1, "copy"
    )


def parity_task(
    batch: int,
    generator: torch.Generator,
    length: int = 16,
) -> TaskBatch:
    """Running parity: after each input bit, emit the XOR of the prefix so far.

    Tokens alternate ``bit, parity``, so the target after a bit is that bit's
    running parity. The answer is never in the input prefix on its own — it
    needs the accumulated state — which is what makes this a state-tracking
    test rather than a local-pattern test. Odd positions are unsupervised: the
    next bit is random and cannot be predicted.
    """
    bits = torch.randint(0, 2, (batch, length), generator=generator).long()
    running = torch.cumsum(bits, dim=1) % 2
    tokens = torch.stack([bits, running], dim=2).reshape(batch, 2 * length)
    supervise = torch.zeros(batch, 2 * length, dtype=torch.bool)
    supervise[:, 0::2] = True
    return TaskBatch(tokens, _shift_targets(tokens, supervise), 2, "parity")


TASKS: Dict[str, Callable[..., TaskBatch]] = {
    "mqar": mqar_task,
    "copy": copy_task,
    "parity": parity_task,
}


def make_batch(
    task: str, batch: int, generator: torch.Generator, **kwargs
) -> TaskBatch:
    """Dispatch to a task by name, forwarding only the arguments it accepts."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r} (expected one of {sorted(TASKS)})")
    return TASKS[task](batch, generator, **kwargs)
