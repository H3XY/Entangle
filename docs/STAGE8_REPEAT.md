# Stage 8 on `ibm_fez`, run 2: design fixed before submission

Committed before the job was submitted. Run 1 (job `dcku9fsf4m3s73cgpod0`, 21 Dec 2026)
was already known, so this fixes the repeat, not the original analysis.

**Reporting rule.** Run 2 is reported whichever way it comes out, including if the QNN
needs as many copies as the baselines or more. No criterion decides whether it counts.
If the job fails or returns incomplete data, that is reported, and any resubmission is
listed as such.

**Design, unchanged from run 1**
- The 2,800 archived circuits of run 1 (`results/ibm_raw/dcku9fsf4m3s73cgpod0.qpy.gz`),
  submitted gate for gate with no new transpilation: 3 qubits, depth 2, the same 60 test
  and 40 calibration states.
- The same physical qubits: 109, 108, 106, 118, 111, 110, 107, 112. If any is out of
  service, the job is not submitted under this design and the change is recorded here.
- 1,024 copies per state and method: 512 shots per QNN circuit, 37 per shadow circuit.
- The same trained QNN weights, with no retraining on device data.

**Analysis, unchanged from run 1** (`stage8_hardware.py`)
- Readouts are refitted on run 2's own calibration states.
- Primary: copies per test state for 90% accuracy, and the ratio to the QNN for both
  shadow baselines, as bootstrap medians with 95% intervals (400 resamplings of states
  and shots, seed 0). Methods that never reach 90% are counted at 1,024 copies.
- The two runs are reported separately. Any pooled figure is secondary and labelled so.

**What it can show.** Both runs use the same states and circuits, so the difference
between them reflects the device and shot noise, not variation over states. Two runs do
not measure a distribution, and one size says nothing about scaling.

**Command**

```bash
python stage8_hardware.py --repeat ibm_fez --tag ibm_fez_run2 --backend ibm_fez
```
