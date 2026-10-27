# Sources and notices

The training recipe and native decoder were extracted from `kothasuhas/hard_dl` at the experiment snapshot recorded in `assets/provenance.json`. Other experiments, assignments, caches, and the original Git history are not included in this repository.

- `experiments/true_target/assignment2_hyperball.py` is copied verbatim from [DL Alchemy Assignment 2](https://github.com/deep-learning-alchemy/assignments/blob/069e18c52c93a0c6626b00f1c79de070ba30275f/experiments/a2/hyperball.py). SHA256: `3e959f40e30de794ef2352a955cf1bf9b5c8361bb88d9839591fdd821239e35d`. Its adapter verifies the pinned hash.
- The MuonH backend retains the exact `MatrixOptimizer`, `factory`, and `orthogonalize` definitions used for the measured runs, relocated out of the unrelated DNA/stability experiment packages. The Newton–Schulz convention comes from Keller Jordan's Muon implementation, under the [retained MIT license](licenses/Muon-MIT.txt).
- Hyperball projection and MuonH output-head routing follow [Levanter's MuonH implementation](https://github.com/marin-community/levanter/blob/main/src/levanter/optim/muonh.py), an Apache-2.0 project. The code here is the existing PyTorch implementation used in these experiments.
- The model uses the Llama architecture through transformers for training and an equivalent native PyTorch decoder for sampling/evaluation. Its small target weights were trained from scratch on DCLM; no pretrained Llama weights are bundled.

Original per-run source fingerprints remain in the measured result snapshots. The standalone MuonH adapter fingerprints its relocated source files for new runs; relocation changes source-file hashes without changing the optimizer definitions. The initialization audit uses the recorded config and preserved initializer, rather than requiring historical Git objects from the original repository.
