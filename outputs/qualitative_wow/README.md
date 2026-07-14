# AV-AND qualitative figures

Protocol: `group`

The figures are generated from the completed AV-AND feature cache and trained
linear probes. No raw videos are required. Each card contains ten temporal
segments and compares clean and intervened decisions from early concatenation
and AV-AND v2 Full. Feature-energy traces summarize the precomputed audio and
visual embeddings; the purple curve is AV-AND reliability and the dashed line
is the validation-selected gate threshold.

Files:

- `00_qualitative_storyboard`: one representative case from each narrative.
- `01_clean_rescue_cases`: clean cases improved by AV-AND.
- `02_cross_modal_conflict_cases`: cross-class audio or visual swaps.
- `03_unimodal_leakage_cases`: audio/visual removal cases.
- `04_temporal_shift_cases`: two-second audio shift cases.
- `05_failure_cases`: clean cases rejected or harmed by the gate.
- `selected_qualitative_cases.csv`: reproducible case selection manifest.
