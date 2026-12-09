---
name: movement
description: Plan and run a "movement" on an open-source repo, meaning a short campaign of small PRs that share one idea and one measured score, instead of one-off PRs. Use when asked to plan contribution work, pick what to work on next, turn a cluster of issues into a strategy, or "work in movements".
---

# Movements: PRs with a purpose

A movement is one idea, one score that measures it, and a short run of small
PRs ("hops"). Each hop lands on its own and moves the score. The output is a
strategy doc, kept current as hops land, that a maintainer can read in two
minutes.

Why bother: maintainers review a story faster than a pile. Each PR stays small,
but they all point the same way, and the score shows progress without anyone
having to trust you.

## 1. Find the thread

Look for one idea that three or more open things circle. Read, don't guess:

- **Demand.** What users asked for: issues, discussions, chat or stream
  feedback. Rank by how often people ask.
- **Open issues.** Group them by root cause, not by label. A good thread
  explains 3–6 issues that look unrelated.
- **The idea register / roadmap,** if the project keeps one. Name which threads
  or ideas the movement advances.
- **Who already owns it.** Before you commit to a thread, check claimed issues
  and open PRs, drafts included, for every issue it touches. Someone else's lane
  gets reviewed, not duplicated, and that can reshape the whole thread.
- **What the code already knows.** The best movements use data the system
  already has (for example, "it draws its own sheets, so it knows what every
  label should say"). That makes the check cheap and hard to argue with.

Write the idea as **one sentence a user would care about**, not an
implementation. Good: "A sheet never prints something wrong, crowded or missing
without saying so." Bad: "Add a sheetProof function."

## 2. Build the score first

Before fixing anything, write the check that measures the problem, and run it
on the project's own showcase or test models.

- A few **finding kinds**. Map each one to the issues it covers.
- Each finding names **where** (file, sheet, element ids, location), so it
  becomes a ticket on its own.
- Record a **baseline** with real numbers. Split noise from signal honestly. If
  80% of hits come from two dense outliers, say so, and headline the rest.
- **Prove the check fires.** Run a negative control: break something on
  purpose and confirm the check catches it. A clean "0" from an unproven check
  means nothing.
- **Check coverage.** If the showcase model never exercises some issues in your
  thread, add small synthetic probes for them, and say so.
- **Split by stage.** If the check spans a pipeline (export then import, build
  then run, server then client), sort each failure by the stage that caused it
  before you plan hops. Different stages are often different people's lanes.
- Record the **commit and the exact commands**, so another seat can rerun the
  baseline.
- Hold it with a **ratchet**: a test that fails if the count goes up. It may
  only go down.

The baseline is your first PR, or your prep if the PR cap is full. It also
turns every finding kind into a list of starter tickets for newcomers.

## 3. Plan the hops

List hops as P0, P1, and so on. For each, give:

- the branch name and the issue it closes;
- the code it changes, as `file:line` at the pinned commit;
- the **target in score terms**. Example: "A-105: 13 of 13 tags placed, today
  8 placed and 5 refused";
- where a user would **see it** (a panel, a lint rule, a badge), not only a
  test.

Order hops so each one lands alone. End with the **visible feature**, the thing
a user notices (for example, a count badge on every sheet that reaches 0).

## 4. Rules of play

- **Respect the PR cap.** Keep prep on your fork and queue it for slots. Write
  the queue order down.
- **Leave good-first issues to newcomers.** Your score can flag them, which
  makes a nice first PR for someone else.
- **Review, don't duplicate.** If someone already has a PR on a hop, review
  theirs. If a reporter already has the fix, hand them the claim.
- **No decision asks on reversible choices.** Pick the stronger option, build
  it, and let the PR carry its own evidence: tests, before/after numbers, a
  reproduction. For choices that are hard to undo (a file format, a schema, a
  default users will see), pick the conservative option and say why in the PR.
- **Prove "no regressions".** When a fix moves things around, add a test that
  the new behaviour is a superset of the old (nothing that used to work got
  dropped).
- **Label every number.** Say whether it was ran, sampled, or is a design
  target.

- **Say how it fails.** Name two or three ways the score could lie, or the
  movement could collide with other work. Put them in the strategy doc.

## 5. The strategy doc

Use `TEMPLATE.md` next to this file. Keep it in the repo or fork as
`STRATEGY-<NAME>-<DATE>.md`. Update the "Prepped" section in place as hops
land, with commits and numbers. Never append a new copy.

When a hop opens as a PR, link the strategy doc only if the maintainers want
it. The PR must make sense without it.
