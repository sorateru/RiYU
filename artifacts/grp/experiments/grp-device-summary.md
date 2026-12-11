# GRP CPU / MPS preliminary benchmark

Model A, 1,000 matches, 20 epochs, batch size 256, seed 42, and Early Stopping disabled.

| Device | Training seconds | Test inference seconds | µs/sample | Peak process memory | Peak MPS memory |
|---|---:|---:|---:|---:|---:|
| CPU | 1.8195 | 0.005780 | 1.404 | 435,994,624 B | — |
| MPS | 8.0669 | 0.027938 | 6.788 | 594,165,760 B | 19,644,416 B |

For this small MLP and dataset, CPU was 4.43× faster for training and 4.83× faster for test inference. This result does not generalize to wider models or larger batches.
