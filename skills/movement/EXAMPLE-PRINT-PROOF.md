# Print Proof: a sheet never prints something wrong, crowded or missing without saying so (strategy, 9 Dec 2026)

**The idea:** MutinyBIM draws its own sheets, so it knows what every label, tag, schedule cell and title field should say and where it should sit. A sheet can be checked against the model that printed it, at no extra cost, and every disagreement can be named.

**Why now:**
- **Demand:** on the project's 7 Dec livestream, trust and review came first, then schedule ↔ one-line ↔ model consistency, then metric for EU users. The drawing set is what an engineer stamps and a reviewer reads.
- **Open issues it explains:**
  - #716: a title field dropped silently (fixed, merged as #773).
  - #718: crowded auto tags (PR #806).
  - #746: a label lands in the wrong room (good-first, left for newcomers).
  - #659: metric on panels and sheets (the reporter has the panel fix; sheets follow).
  - #747: fire rating in a door schedule (docs).
  - #755: panel name on a schedule (another contributor's PR #757).
- **Register items it advances:** IDEA-309, a printed schedule as a second reviewer.
- **Owned by others (review, don't duplicate):** #757 (#755); the #659 Selection panel fix (its reporter).
- **Host repo rules every hop follows** (AGENTS.md): each feature lives on a Showcase sheet, is exposed in the script kit with a runnable example and regenerated docs, and is checked live through the dev server and the local MCP server. Run each touched package's whole test folder. PR cap 3 ready, 3 draft, 5 open.

## The score

`sheetProof(model, sheetId)` (and `documents.proofSheet` in scripts) returns findings of these kinds. Each names the sheet, the ids involved and the paper location.

| kind | fault or need | the problem shows when… | issues |
|---|---|---|---|
| collision | fault | two printed labels overlap by 1 mm or more | #718 |
| label_off_host | fault | a room or space label prints outside its outline | #746 |
| value_mismatch | fault | a printed value disagrees with its element, or a title field is set but not printed | #716, IDEA-309 |
| unit_leak | fault | a metric model prints a length the kernel formatted in feet and inches | #659 |

**Pinned commit:** `ebf5f29f`. **Rerun:** `npx jest packages/bim-first-party/__tests__/print-proof-baseline.test.ts`

**Baseline (9 Dec, ran):** 57 Showcase sheets.
- Imperial: 1,783 collisions, but 131 outside the dense views (two campus overviews, G-721's phase plans, E-104). 0 labels off their host. 1 value mismatch, on purpose: G-024 shows a title field with no room to print.
- Metric: 1,857 collisions (133 outside dense views), 946 generated unit leaks. Typed text and trade sizes (4" PVC) are counted apart and not scored.
- Noise: text boxes are estimated, so some collisions are false positives. The 131 haven't had their eyeball pass yet.
- Negative control: lowering any ceiling by one fails the test and names the number.
- Faults only: every count is the Showcase as shipped. No synthetic probes.

**Ratchet:** `print-proof-baseline.test.ts`, ceilings not exact counts. A first version used exact counts and broke within a day, as other merges added sheets. Lands as P0 (#807).

## The hops

- **P0. The score** (`claude/print-proof`, #807). `sheetProof`, the `labels-collide-on-sheet` lint rule in the Checks panel, `documents.proofSheet` with a runnable example, and the ratchet.
- **P1. Metric schedules** (closes part of #659). Changes: `packages/bim-kernel/src/schedules/engine/session.ts:502`, `scheduleProfile`, which falls back to US feet-inches whatever the model's units. Moves: metric unit leaks, 946 → the share not from schedules. Seen in: every schedule on a metric sheet.
- **P2. Tags, dimensions and elevations follow the model's units.** Changes: the tag and dimension text helpers. Moves: metric unit leaks → 0 generated.
- **P3. Schedules as a second reviewer** (IDEA-309). Each schedule cell is compared with the model field it came from; each disagreement is classed as a model error, rule error or design question. Moves: value mismatches found on purpose-built sheets.
- **P4. The visible feature: "Proof" on every sheet.** A sheet tab badge with the count of open findings; issuing a sheet warns while it isn't 0.
- **Plain PR, moves no number:** #718 auto tags (#806). The Showcase places A-105's tags by hand and never runs the tag planner, so the ratchet can't see it. Its own test shows A-105 going from 8 tags placed to 13 of 13.

**Done when:** generated unit leaks reach 0, and collisions outside dense views stop falling after the eyeball pass sorts real ones from estimate noise. Dense views and typed text are out of scope.

## Rules of play

- **Queue:** one list across all movements, kept in the contributor's lane register, not here.
- **Shared numbers:** unit_leak is also counted by the Speak Up movement's metric line. Print Proof owns it; Speak Up reads it.
- **Left for newcomers:** #746. Print Proof flags it, which makes a good first PR.
- **Others' PRs:** review #757 (#755) instead of duplicating it.

## How this movement fails

1. **Estimated boxes.** Collisions come from estimated text extents, not rendered glyphs. A font or spacing change can move the count without any sheet changing.
2. **Dense views dominate.** Five views hold most collisions. A hop that thins those views would "win" big without fixing anything a reader notices; keep the outside-dense count as the headline.
3. **Showcase churn.** Every feature PR adds to the Showcase, so the counts can rise for reasons Print Proof doesn't own. Ceilings fail loudly when that happens; the fix is the new sheet, not the ceiling.

## Score log (one line per hop as it lands)

Branch state: `gh pr list --author @me --state all` and `git log --oneline upstream/main..<branch>`

| hop | PR | number | before → after | ran? |
|---|---|---|---|---|
| P0 | #807 | collisions outside dense views (imperial) | — → 131 | ran |
| P0 | #807 | generated unit leaks (metric) | — → 946 | ran |
