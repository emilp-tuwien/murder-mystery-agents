Workflow progress for thesis-final-matrix

- Workflow stage: collecting
- Planned total runs: 48
- Completed runs: 8
- Usable runs: 7
- Invalid runs: 1
- Conditions: 2
- Minimum usable runs per condition: 2

Thresholds:
- Pilot-ready: 5 usable runs / condition
- Interim-analysis-ready: 12 usable runs / condition
- Final-analysis-ready: 24 usable runs / condition

Per-condition status:
- passive-concealment: planned=24, completed=5, usable=5, invalid=0, warnings=3
  remaining_to_pilot=0, remaining_to_interim=7, remaining_to_final=19
- active-deception: planned=24, completed=3, usable=2, invalid=1, warnings=3
  remaining_to_pilot=3, remaining_to_interim=10, remaining_to_final=22

Recommendations:
- Inspect run_validation.json files for invalid runs before interpreting condition-level metrics.
- Keep collecting until each condition has at least 5 usable runs for pilot comparison.
