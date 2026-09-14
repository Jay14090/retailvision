# Final demonstration

One command, one stored run, three stories — told from the event store with the
confidence the system recorded at every step.

```bash
python scripts/download_models.py --all     # once
python scripts/make_rehearsal_clip.py       # once; seeded, so always the same footage
python -m retailvision demo                 # the whole footage, then the dashboard
```

The command prints the stories and writes them to `outputs/demo/story.md`. Run it twice:
the second run reports whether every stored row reproduced. Then open the dashboard at
<http://localhost:8501> — the run is called `demo`.

> **What this is and is not.** The footage is synthetic: real photographs of people
> composited onto a drawn store (`docs/rehearsal-footage.md`). The transactions are
> synthetic. The demonstration shows the system working end to end and repeating
> itself. It shows nothing about how accurate it would be in a real shop — that is
> `docs/evaluation.md`, measured on public benchmarks.

## How the stories are chosen

A demonstration that picks its most flattering example proves nothing, so none of this
is picked by hand (`DECISIONS.md` D-039):

- **The customer** is the non-staff person seen by more than one camera who has a
  MATCHED transaction, taking the highest cross-camera match confidence. If nobody
  qualifies, the story says so.
- **The employee** is whoever is marked as staff. The automatic rule cannot see
  somebody standing behind a counter (D-015), so the full-footage demo assigns the
  rehearsal footage's staff walker by hand — global id G004, identified by comparing
  every track box with the footage's own ground truth. On `--limit` runs nobody is
  assigned, because global ids are numbered differently on shortened footage.
- **The store** flags retail zones at or above median dwell, visited by at least two
  customers, where nobody was linked to a matched purchase in that zone's category.

## What the run on the development machine told

Fingerprint `71830aa85df12938`, reproduced by a second full run; peak VRAM 142 MiB of a
3500 MiB budget. Recorded under the zone layout D-043 introduced. Before D-043 the same
footage gave `3c16f0361af93a66`: a different layout stores different zone rows, so the
fingerprint moved with it — and since D-043 the demo recognises a changed configuration
and starts a new baseline instead of reporting it as an unexplained difference.

### The customer — G001

| Step | What was recorded |
|---|---|
| Camera 1 sees the visitor | cam01 track #1, 0.0 to 3.5 s — a new identity |
| Global ID created | G001 |
| Browses | Electronics, 15.0 s |
| Camera 2 sees the same person | cam02 track #14 at 13.3 s — appearance similarity 0.94, match confidence 0.93; track #16 at 16.0 s — 0.98, 0.94 |
| Moves on | Grocery 3.3 s → Checkout 1.7 s → Accessories 2.4 s → Clothing 4.0 s |
| POS transaction | T0002 at 26.5 s — rice ×2, Grocery, ₹360.00 |
| Linked to G001 | MATCHED, score 0.61, confidence 0.21 — correct by the synthetic feed's ground truth |

What the system itself says is unreliable about this journey: it began in Electronics
rather than at the entrance, so it is probably a fragment of a longer visit; and all
five zone visits were mostly within a metre of a zone boundary, inside the measured
position error.

**Where this differs from the brief's example:** the brief's visitor passes through
Accessories on the way to the till. Under D-043's larger zones G001's recorded path does
reach Accessories — but for 2.4 s *after* the checkout, not before it — and the story
reports the order that was recorded rather than the one in the example. (Under the
previous, smaller zones the same walk recorded only Electronics, Grocery and Checkout:
the aisle floor it crossed belonged to no zone then.)

### The employee — EMP001

| Step | What was recorded |
|---|---|
| Assigned a global ID | G004 → EMP001, by a person (an assertion, not a measurement) |
| Observed activity, over sampled frames | MOVING ×17, STATIONARY ×16, UNKNOWN ×1 — 34 samples |
| Customer interaction indicator | 0 samples |
| Time in work zone | 0 samples with a floor position inside it |

The two zeros are real results, not missing features. This person stands behind the
counter, the counter hides their legs, and the bottom of their detection box — the
system's estimate of where their feet are — lands outside the store plan (D-015). With
no usable floor position, neither the distance to a customer nor the work-zone test has
anything to measure. These are counts of sampled frames: not seconds, not a share of a
shift, and not a statement about how much work anybody did.

### The store

| Zone | Dwell | Customers | Matched purchases in category | |
|---|---:|---:|---:|---|
| Clothing | 118.2 s | 12 | 0 | **flag for manager review** |
| Accessories | 69.3 s | 12 | 1 | 1 visitor(s) linked to a matched Accessories purchase |
| Electronics | 45.3 s | 5 | 0 | below the 57.3 s median |
| Grocery | 41.4 s | 10 | 1 | below the 57.3 s median |

A flag is a question for someone who knows the store — why do people spend time here
without an observed purchase? — not an answer. It is an association, not a cause; it is
stated in counts because no zone had the 20 visitors needed for a rate; a purchase counts
for a zone only if its category is that zone's name; and zone assignment inherits the
boundary error D-013 measured.

## On the dashboard

- **Customer Journeys** — pick `J001 — G001`: its path, which cameras saw it with the
  confidence of each match, and the purchase linked to it.
- **Zones** — "Flagged for manager review", with the caveats.
- **Employees** — EMP001's observed states as counts of sampled frames.
- **POS & Sales** — both transactions and their match states.
- Every page's sidebar has **Privacy & limits of this prototype**.
