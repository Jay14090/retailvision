# Evaluation

**Rule: metrics are measured, never asserted.** Where no ground truth exists,
this document says `NOT EVALUATED`. An honest gap is better than an invented number.

## Status

| Component | Metric | Ground truth available? | Result |
|-----------|--------|-------------------------|--------|
| Person detection | precision / recall / mAP | not yet | NOT EVALUATED |
| Local tracking | IDF1, ID switches, MOTA | not yet | NOT EVALUATED |
| Cross-camera re-ID | Rank-1, mAP | not yet | NOT EVALUATED |
| Zone mapping | positional error (metres) | not yet | NOT EVALUATED |
| POS association | precision / recall / unmatched / ambiguous rate | synthetic — known by construction | NOT EVALUATED |
| Employee activity | agreement vs. manual interval labels | not yet | NOT EVALUATED |

Populated during Phase 21.

## Method (planned)

### Detection
Evaluated on annotated frames from a benchmark dataset, not on the demo footage.

### Tracking
IDF1 and ID-switch counts on a sequence with public tracking annotations.
MOTA reported alongside, with the usual caveat that it under-weights identity errors.

### Cross-camera re-ID
Rank-1 and mAP on a standard person re-ID benchmark — measuring the *embedding*,
separately from the association logic that consumes it.

### Zone mapping
Homography error measured by mapping known floor points and reporting the
distance between predicted and true position. Reported in metres, with the
distribution, not just a mean.

### POS association
The demo POS data is synthetic, so the correct pairing is known by construction.
This gives genuine precision/recall for the association scorer — while being
clear that synthetic data is an easier problem than reality.

### Employee activity
Heuristic states compared against a small set of **manually annotated intervals**.
Reported as agreement on a named sample size, e.g. "agreement on 41/50 intervals",
never as a headline accuracy figure.

## What will not be reported

- Accuracy figures copied from papers or from other systems.
- Metrics on data the thresholds were tuned on, presented as held-out results.
- Any employee metric framed as productivity (see `docs/privacy.md`).  <!-- lang-guard: allow -->
