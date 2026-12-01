# Legacy prototype (not used, not validated)

These are the original closed-loop prototype modules. They are kept for reference only.

- `closed_loop_controller.py`: its LSTM "fatigue risk" forecaster was never trained, so its outputs and the tDCS values they drove are meaningless.
- `neurorehab_actuator.py`: hand-picked FES/torque values driven by the untrained risk score.

Do not report any numbers produced by these files. Their tested replacements are in `src/`:
- `fes_controller.py`
- `drift_forecaster.py`
- `tdcs_safety.py`
- `safety_fuzz.py`

They are run by `run_extension.py` and checked by `tests/test_safety.py`.
