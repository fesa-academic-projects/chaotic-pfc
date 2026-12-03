# Per-initial-condition comparison

Comparison between the versioned mean-based classification in `data/sweeps/`
and the per-initial-condition plurality classification in
`data/sweeps_per_ic/` for the 184 configurations (552,000 grid points).

- `class_changes.csv`: every point whose class changed. `old_class` and
  `new_class` use `0` non-chaotic, `1` chaotic, `2` divergent and `3`
  indeterminate. The last three columns are the per-condition counts
  (non-chaotic, chaotic, divergent).
- `fallback_points.csv`: every point where the per-initial-condition fallback
  fired and the cell mean changed with respect to the versioned checkpoint.
  `old_mode_fallback` is `1` when the versioned run had also recomputed that
  cell with the full spectrum, and `0` when the change comes from applying the
  fallback per condition.
- `summary.txt`: the command output that produced the tables, including the
  global and per-filter agreement, the transitions, the Nc effect and the
  validation against `data/sweeps/`.
