# Stage 8 on aer_simulator_from(ibm_fez) (simulated noise): pure or mixed, 3 qubits, depth 2

Job b8d2f800-ec70-45c7-81a0-9cb4118363ad, 2026-12-22T02:54:44 UTC, 2800 circuits, 151100 shots, not billed. 60 test and 40 calibration states, 1024 copies per state and method. Physical qubits (copy 1 system, ancilla; copy 2 the same): [109, 108, 106, 118, 111, 110, 107, 112].

## Copies of each test state needed for 90%

Readouts refitted on the calibration states. 'Ideal' = noise-free counts through the same analysis. Bootstrap: median [95% interval] over 400 resamplings of states and shots. Ratio = copies relative to the QNN; a method that never reaches the target is counted at 1024 copies there. Shadows: the better of two learners on the test set, which favours them.

| Data | Method | Point estimate | Bootstrap | Ratio to QNN |
|---|---|---|---|---|
| ideal | QNN 2-copy (parity, shared) | 14 | 13 [8, 23] | – |
| ideal | Shadows: global + local purities | 199 | 256 [128, 512] | 19.0 [9.5, 38.5] |
| ideal | Shadows: all subsystem purities | 177 | 225 [124, 380] | 16.6 [8.0, 32.0] |
| device | QNN 2-copy (parity, shared) | 44 | 42 [21, 81] | – |
| device | Shadows: global + local purities | 296 | 406 [226, 891] | 9.9 [3.9, 26.8] |
| device | Shadows: all subsystem purities | 243 | 304 [169, 724] | 8.0 [2.9, 22.6] |

## Accuracy vs copies

| Data | Method | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| ideal | QNN 2-copy (parity, shared) | 0.809 | 0.916 | 0.945 | 0.989 | 0.998 | 1.000 | 1.000 | 1.000 |
| ideal | Shadows: global + local purities | 0.533 | 0.585 | 0.654 | 0.712 | 0.828 | 0.941 | 0.987 | 1.000 |
| ideal | Shadows: all subsystem purities | 0.528 | 0.589 | 0.618 | 0.727 | 0.853 | 0.953 | 0.993 | 1.000 |
| device | QNN 2-copy (parity, shared) | 0.713 | 0.777 | 0.861 | 0.945 | 0.983 | 0.998 | 1.000 | 1.000 |
| device | Shadows: global + local purities | 0.537 | 0.571 | 0.611 | 0.682 | 0.776 | 0.883 | 0.963 | 1.000 |
| device | Shadows: all subsystem purities | 0.518 | 0.559 | 0.605 | 0.706 | 0.806 | 0.907 | 0.971 | 0.983 |

## Noise

- Two-qubit gates per circuit (pure / mixed): QNN 27.3 / 27.2, shadows 9.5 / 9.7.
- Mean shift of the QNN's P(class 1), device minus exact: pure +0.068, mixed +0.033.
- Correlation of measured with true purity: QNN 0.981, shadows 0.935.
