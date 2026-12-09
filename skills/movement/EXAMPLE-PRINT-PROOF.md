# Print Proof: every sheet checks itself (strategy, 9 Dec 2026)

**The idea:** MutinyBIM draws its own sheets, so it knows what every label, tag, schedule cell and title field *should* say and where it should sit. A sheet can be checked against the model that printed it, for free. Speak Up was about calcs never passing a blank; Print Proof does the same for drawings. A sheet never prints something wrong, crowded or missing without saying so.

**Why now:**
- **Livestream (7 Dec):** trust and review came first. Next came schedule ↔ one-line ↔ model consistency, then metric for EU users. The drawing set is what an engineer stamps and a reviewer reads.
- **Open issues already circle it:**
  - #716: a title field dropped silently; done as draft #773.
  - #718: crowded auto tags.
  - #746: a label lands in the wrong room. Good-first, left for a newcomer.
  - #659: metric on sheets (U2/U3).
  - #747: fire rating in a door schedule (docs).
  - #755: panel name on a schedule; another contributor's PR #757.
- **Register threads it advances:**
  - Thread 1: a field that didn't print says so.
  - Thread 2: a printed value traces to its element.
  - Thread 3: a printed sheet knows when it's stale.
  - Plus IDEA-309, a printed schedule as a second reviewer: Station 9's 68-door run, now pointed at our own sheets.

## The scoreboard

`sheetProof(model, sheetId)` returns findings of four kinds. Each names the sheet, the ids involved and the paper location:

| kind | the sheet lies when… | issue |
|---|---|---|
| overlap | two printed labels collide | #718 |
| label_off_host | a room or space label prints outside its outline | #746 |
| value_mismatch | a tag or schedule cell disagrees with its element, or a title field is set but not printed | #716, IDEA-309 |
| unit_leak | a metric model prints ft-in or sq ft | #659 |

The baseline runs over every Showcase sheet, in imperial and metric, and is held by a ratchet: the numbers may only go down. The baseline report goes in `PRINT-PROOF-BASELINE-2026-12-09.md` once lane P0 finishes.

## The hops

- **P0. Print Proof runner and baseline** (lane `claude/print-proof`, prep). It gives the real starting score and turns each kind into a newcomer ticket list.
- **P1. #718: auto tags make room for each other** (lane `claude/auto-tags-718`, prep).
  - Joint placement: most-constrained tag first, then a bounded repair pass that moves an already-placed neighbour to free a spot.
  - Target: A-105's 13 tags all placed (today 8 placed, 5 refused).
  - The overlap count on the scoreboard is the proof.
- **P2. Lint rules from the scoreboard.** `labels-overlap-on-sheet` and `label-outside-room` join the documents pack, next to `title-field-not-printing`. The editor's existing Checks panel shows them, so the sheet speaks up where people already look.
- **P3. Sheets in metric** (U2/U3 from Speak Up). Tags, dimensions, schedules and elevations follow `unitSystem`, building on `claude/metric-leaks`' helpers. The unit_leak count is the scoreboard.
- **P4. Schedules as a second reviewer** (IDEA-309 on our own sheets). Each schedule cell is compared with the model field it came from, and every disagreement is classed: model error, rule error or design question. #747's docs (fire rating in a door schedule) become the worked example.
- **P5. The visible feature: "Proof" on every sheet.** A sheet tab badge gives the count of open findings; click it to list them; fix them and watch it reach 0. Issuing a sheet (the existing issue preflight) refuses or warns while it isn't 0.

## Rules of play (same as Speak Up)

- **PR cap:** 3 ready, 3 draft, 5 total. We're at 5 (#437, #767 and #770 ready; #772 and #773 drafts). Prep lives on the fork until a slot opens.
- **Queue for slots, in order:**
  1. `claude/gauntlet-refs` (Speak Up engine fixes);
  2. `claude/metric-leaks` (#659 panels);
  3. P1 (#718);
  4. P0 with P2.
- **Leave good-first issues to newcomers:** #746 stays theirs. Print Proof flags it, and that makes a nice first PR.
- **Others' PRs:** review #757 (#755) rather than duplicate it.
- **No decision asks to Kenny:** PRs carry their own evidence.

## Prepped tonight (fill in as lanes land)

- [x] **P0: `claude/print-proof` 08a7c826 (on the fork).**
  - First baseline over 56 Showcase sheets, about 2 s each pass. Imperial: 2,449 overlaps and 0 everything else. Metric: 2,565 overlaps and 1,132 unit leaks.
  - Leaks: 735 schedule cells, 157 tags and marks, 18 dimensions.
  - About 80% of overlaps come from the two campus-overview sheets, A-151 and G-901. 675 overlaps are only 0.3–1 mm deep.
  - **Follow-up 11ffa49a (pushed):** the headline now counts collisions (≥ 1 mm) and generated leaks.
    - Imperial: 1,762 collisions, but only 127 outside the 5 dense views (both campus overviews, G-721's phase plans, E-104).
    - Metric: 942 generated unit leaks (plus 122 typed and 68 nominal).
    - A `labels-collide-on-sheet` lint rule (warning, one finding per sheet) is the Showcase surface, in the Checks panel.
  - **Before PR:**
    - Measure the lint rule's cost on a full Showcase check (estimated +2 s).
    - Eyeball the top-10 collisions: some are line-type codes printed in line on purpose.
    - Add a script-kit read.
    - Do the live MCP check.
  - Report: `PRINT-PROOF-BASELINE-2026-12-09.md`.
- [x] **P1: `claude/auto-tags-718` a3e63c4b (on the fork).**
  - A-105 went from 8 placed and 5 refused to 13 of 13 placed, no overlaps.
  - One tag sits across a section cut. It's named in a new `crossing` field, and the hand-drawn sheet does the same.
  - The fixes: phantom obstacles removed (other views' annotations, ceilings in a floor plan); grids and cuts became real obstacles; rooms got a wider fallback ring; a bounded repair pass. The seed model went from 3,712 to 4,124 tags.
  - Follow-up running: prove tagged elements are a superset of main's in every view, and stop the repair pass doubling size tags.
