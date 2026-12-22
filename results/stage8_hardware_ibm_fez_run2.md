# Stage 8 on ibm_fez: pure or mixed, 3 qubits, depth 2

Job dckuntks3rfc73bcsigg, 2026-12-22T03:18:09 UTC, 2800 circuits, 151100 shots, 47 quantum seconds. 60 test and 40 calibration states, 1024 copies per state and method. Physical qubits (copy 1 system, ancilla; copy 2 the same): [109, 108, 106, 118, 111, 110, 107, 112].

## Copies of each test state needed for 90%

Readouts refitted on the calibration states. 'Ideal' = noise-free counts through the same analysis. Bootstrap: median [95% interval] over 400 resamplings of states and shots. Ratio = copies relative to the QNN; a method that never reaches the target is counted at 1024 copies there. Shadows: the better of two learners on the test set, which favours them.

| Data | Method | Point estimate | Bootstrap | Ratio to QNN |
|---|---|---|---|---|
| ideal | QNN 2-copy (parity, shared) | 14 | 13 [8, 23] | – |
| ideal | Shadows: global + local purities | 210 | 256 [128, 512] | 19.0 [9.5, 38.5] |
| ideal | Shadows: all subsystem purities | 175 | 225 [124, 380] | 16.6 [8.0, 32.0] |
| device | QNN 2-copy (parity, shared) | 82 | 74 [32, 144] | – |
| device | Shadows: global + local purities | 253 | 416 [228, 813] | 5.7 [2.4, 14.6] |
| device | Shadows: all subsystem purities | 227 | 345 [196, 724] | 4.5 [2.0, 13.1] |

## Accuracy vs copies

| Data | Method | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| ideal | QNN 2-copy (parity, shared) | 0.834 | 0.912 | 0.957 | 0.988 | 1.000 | 1.000 | 1.000 | 1.000 |
| ideal | Shadows: global + local purities | 0.544 | 0.572 | 0.631 | 0.692 | 0.822 | 0.932 | 0.990 | 1.000 |
| ideal | Shadows: all subsystem purities | 0.561 | 0.580 | 0.632 | 0.738 | 0.847 | 0.964 | 0.993 | 1.000 |
| device | QNN 2-copy (parity, shared) | 0.705 | 0.751 | 0.814 | 0.874 | 0.948 | 0.988 | 0.996 | 1.000 |
| device | Shadows: global + local purities | 0.553 | 0.543 | 0.608 | 0.657 | 0.784 | 0.902 | 0.970 | 1.000 |
| device | Shadows: all subsystem purities | 0.559 | 0.540 | 0.602 | 0.688 | 0.814 | 0.918 | 0.973 | 1.000 |

## Noise

- Two-qubit gates per circuit (pure / mixed): QNN 27.3 / 27.2, shadows 9.5 / 9.7.
- Mean shift of the QNN's P(class 1), device minus exact: pure +0.104, mixed +0.037.
- Correlation of measured with true purity: QNN 0.962, shadows 0.932.
