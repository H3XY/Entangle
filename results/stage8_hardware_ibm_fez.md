# Stage 8 on ibm_fez: pure or mixed, 3 qubits, depth 2

Job dcku9fsf4m3s73cgpod0, 2026-12-22T02:47:22 UTC, 2800 circuits, 151100 shots, 47 quantum seconds. 60 test and 40 calibration states, 1024 copies per state and method. Physical qubits (copy 1 system, ancilla; copy 2 the same): [109, 108, 106, 118, 111, 110, 107, 112].

## Copies of each test state needed for 90%

Readouts refitted on the calibration states. 'Ideal' = noise-free counts through the same analysis. Bootstrap: median [95% interval] over 400 resamplings of states and shots. Ratio = copies relative to the QNN; a method that never reaches the target is counted at 1024 copies there. Shadows: the better of two learners on the test set, which favours them.

| Data | Method | Point estimate | Bootstrap | Ratio to QNN |
|---|---|---|---|---|
| ideal | QNN 2-copy (parity, shared) | 13 | 13 [8, 23] | – |
| ideal | Shadows: global + local purities | 210 | 256 [128, 512] | 19.0 [9.5, 38.5] |
| ideal | Shadows: all subsystem purities | 175 | 225 [124, 380] | 16.6 [8.0, 32.0] |
| device | QNN 2-copy (parity, shared) | 78 | 81 [38, 156] | – |
| device | Shadows: global + local purities | 371 | 512 [242, 1024] | 6.7 [2.8, 18.0] |
| device | Shadows: all subsystem purities | 287 | 406 [223, 1024] | 5.2 [2.2, 16.0] |

## Accuracy vs copies

| Data | Method | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| ideal | QNN 2-copy (parity, shared) | 0.833 | 0.922 | 0.954 | 0.988 | 1.000 | 1.000 | 1.000 | 1.000 |
| ideal | Shadows: global + local purities | 0.527 | 0.587 | 0.629 | 0.692 | 0.822 | 0.932 | 0.990 | 1.000 |
| ideal | Shadows: all subsystem purities | 0.525 | 0.594 | 0.628 | 0.738 | 0.847 | 0.964 | 0.993 | 1.000 |
| device | QNN 2-copy (parity, shared) | 0.698 | 0.742 | 0.808 | 0.882 | 0.946 | 0.979 | 1.000 | 1.000 |
| device | Shadows: global + local purities | 0.540 | 0.567 | 0.596 | 0.671 | 0.718 | 0.851 | 0.942 | 0.983 |
| device | Shadows: all subsystem purities | 0.538 | 0.571 | 0.598 | 0.678 | 0.763 | 0.889 | 0.955 | 1.000 |

## Noise

- Two-qubit gates per circuit (pure / mixed): QNN 27.3 / 27.2, shadows 9.5 / 9.7.
- Mean shift of the QNN's P(class 1), device minus exact: pure +0.108, mixed +0.043.
- Correlation of measured with true purity: QNN 0.962, shadows 0.931.
