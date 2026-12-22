# Stage 8 on fake_marrakesh (simulated noise): pure or mixed, 3 qubits, depth 2

Job 7acb214e-7ad2-4951-8e10-15c5256be1b3, 2026-12-22T02:39:04 UTC, 2800 circuits, 151100 shots, not billed. 60 test and 40 calibration states, 1024 copies per state and method. Physical qubits (copy 1 system, ancilla; copy 2 the same): [11, 12, 10, 18, 15, 14, 13, 19].

## Copies of each test state needed for 90%

Readouts refitted on the calibration states. 'Ideal' = noise-free counts through the same analysis. Bootstrap: median [95% interval] over 400 resamplings of states and shots. Ratio = copies relative to the QNN; a method that never reaches the target is counted at 1024 copies there. Shadows: the better of two learners on the test set, which favours them.

| Data | Method | Point estimate | Bootstrap | Ratio to QNN |
|---|---|---|---|---|
| ideal | QNN 2-copy (parity, shared) | 14 | 13 [8, 23] | – |
| ideal | Shadows: global + local purities | 210 | 256 [128, 512] | 19.0 [9.5, 38.5] |
| ideal | Shadows: all subsystem purities | 175 | 225 [124, 380] | 16.6 [8.0, 32.0] |
| device | QNN 2-copy (parity, shared) | 31 | 32 [15, 53] | – |
| device | Shadows: global + local purities | 223 | 312 [181, 645] | 9.4 [4.3, 24.6] |
| device | Shadows: all subsystem purities | 198 | 256 [128, 512] | 8.0 [3.6, 20.2] |

## Accuracy vs copies

| Data | Method | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| ideal | QNN 2-copy (parity, shared) | 0.817 | 0.914 | 0.957 | 0.988 | 1.000 | 1.000 | 1.000 | 1.000 |
| ideal | Shadows: global + local purities | 0.585 | 0.571 | 0.631 | 0.692 | 0.822 | 0.932 | 0.990 | 1.000 |
| ideal | Shadows: all subsystem purities | 0.558 | 0.577 | 0.632 | 0.738 | 0.847 | 0.964 | 0.993 | 1.000 |
| device | QNN 2-copy (parity, shared) | 0.764 | 0.808 | 0.904 | 0.968 | 0.992 | 0.999 | 1.000 | 1.000 |
| device | Shadows: global + local purities | 0.554 | 0.558 | 0.642 | 0.683 | 0.807 | 0.923 | 0.985 | 1.000 |
| device | Shadows: all subsystem purities | 0.551 | 0.564 | 0.622 | 0.718 | 0.834 | 0.938 | 0.992 | 1.000 |

## Noise

- Two-qubit gates per circuit (pure / mixed): QNN 30.0 / 30.2, shadows 6.0 / 6.0.
- Mean shift of the QNN's P(class 1), device minus exact: pure +0.040, mixed +0.019.
- Correlation of measured with true purity: QNN 0.989, shadows 0.950.
