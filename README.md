# More Fine grained MoE

Independent AIFlow research prototype. This repository is not BLM 0.5 and contains no files or checkpoints from that repository.

We separate the decision of **which expert computation to run** from the decision of **which token to emit**. This Python 3.10+ demonstrator uses synthetic weights and a deterministic policy, not a trained router or a production language model.

```sh
python moe_reference.py
python -m unittest discover -s tests -v
```

See [Architecture and experiment protocol](docs/ARCHITECTURE.md), which also contains a Korean explanation. Simulated byte movement and toy negative log-likelihood are not real hardware or model benchmarks.
