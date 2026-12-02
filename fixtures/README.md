# Numerical conformance fixtures

`tiny-model.json` contains 368 deterministic **untrained** float32 weights for a
16-token vocabulary, embedding width 4, hidden width 6 and local window 4.
`parity.json` contains Python reference trajectories for 13 tokens at recurrent
depths 1, 2 and 4. The sequence wraps the local window more than once.

These tiny files are intentionally committed so a Rust change can be checked
against fixed data. They are not pretrained language-model weights or benchmark
results. Keep trained checkpoints under the ignored `artifacts/` directory.

After intentionally changing the model contract, regenerate with:

```bash
python -m elliot export-fixture --checkpoint fixtures/tiny-model.json --output fixtures/parity.json
```

Do not regenerate fixtures merely to hide a parity failure. Review the equations,
format version and both implementations together. Cross-language tolerance is
`abs(actual - expected) <= 1e-5 + 1e-4 * abs(expected)`.
