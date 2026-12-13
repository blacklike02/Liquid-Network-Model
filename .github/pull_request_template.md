## Summary

<!-- What does this change do, and why? -->

## Checklist

- [ ] Tests run: `python -m unittest discover -s tests -v` (note pass/skip counts and CPU/CUDA)
- [ ] If LTC/Triton kernels were touched: `tests/check_triton_mixed.py` run separately
- [ ] `git diff --check` is clean
- [ ] Docs updated in English and Russian (`README.md` / `README.ru.md`) if behavior changed
- [ ] No checkpoints, datasets, caches, or raw logs committed
- [ ] Checkpoint/architecture compatibility considered (saved settings, tokenizer IDs, tensor meanings unchanged unless intentional and documented)
