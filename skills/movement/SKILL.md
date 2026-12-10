---
name: movement
description: Plan and run a "movement" on an open-source repo, meaning a short campaign of small PRs that share one idea and one measured score, instead of one-off PRs. Use when asked to plan contribution work, pick what to work on next, turn a cluster of issues into a strategy, or "work in movements".
---

# Movements: one score, then small PRs that move it

A movement is one idea, one score that measures it, and a short run of small
PRs ("hops"). The score lands in the repo first, as a test. Each hop after it
lands on its own and lowers a number the score already holds. The output is a
strategy doc a maintainer can read in two minutes, plus a score log that shows
what each hop moved.

Why try it: each PR stays small and carries its own number, so a reviewer can
see progress without trusting you. Whether maintainers review a movement faster
than separate PRs is untested; measure it on your repo before claiming it.

## 0. The host repo's rules come first

Before anything else, read the repo's CONTRIBUTING, AGENTS (or similar) and PR
templates. Copy their ready checklist into every hop: demo or showcase
requirements, docs and examples, the test folders to run, issue-first rules,
claim limits, PR caps. A movement never overrides them. If the repo asks for an
issue before a change, that issue is hop zero.

## 1. Find the thread

Look for one idea that three or more open things circle. Read, don't guess:

- **Demand.** What users asked for: issues, discussions, chat or stream
  feedback. Rank by how often people ask.
- **Open issues.** Group them by root cause, not by label. A good thread
  explains 3–6 issues that look unrelated.
- **The idea register / roadmap,** if the project keeps one. Name which items
  the movement advances, and check that each one really says what you claim.
- **Who already owns it.** Check claimed issues and open PRs, drafts included,
  for every issue it touches. Someone else's lane gets reviewed, not
  duplicated, and that can reshape the whole thread.
- **What the code already knows.** The best movements use data the system
  already has (for example, "it draws its own sheets, so it knows what every
  label should say"). That makes the check cheap and hard to argue with.

Write the idea as **one sentence a user would care about**, not an
implementation. Good: "A sheet never prints something wrong, crowded or missing
without saying so." Bad: "Add a sheetProof function."

If nobody upstream asked for it, it's a feature, not a movement. Ship it as a
plain PR or keep it in your own project.

## 2. Build the score first, and land it first

Before fixing anything, write the check that measures the problem, and run it
on the project's own showcase or test models.

- A few **finding kinds**. Map each one to the issues it covers.
- Each finding names **where** (file, sheet, element ids, location), so it
  becomes a ticket on its own.
- Record a **baseline** with real numbers. Split noise from signal honestly. If
  80% of hits come from two dense outliers, say so, and headline the rest.
- **Count faults and needs apart.** A fault is something the project ships
  wrong today. A need is a missing feature, often found with a synthetic probe.
  A score made only of probes you wrote to fail measures your plan, not the
  project.
- **Prove the check fires.** Run a negative control: break something on
  purpose and confirm the check catches it. A clean "0" from an unproven check
  means nothing.
- **Split by stage.** If the check spans a pipeline (export then import, build
  then run, server then client), sort each failure by the stage that caused it
  before you plan hops. Different stages are often different people's lanes.
- Record the **commit and the exact commands**, so another seat can rerun the
  baseline.
- Hold it with a **ratchet test using ceilings, not exact counts.** Exact
  counts break the moment another contributor adds to the showcase, and they
  never heard of your test. A ceiling fails only when a number goes up, names
  the number, and lets any change lower it. Lower the ceiling in the same PR
  that lowers the number.

**The score is your first PR.** No hop opens before it, because a hop can't
claim a number the repo doesn't hold yet. If the PR cap is full, the score gets
the next slot, ahead of any fix.

## 3. Plan the hops

List hops as P0 (the score), P1, and so on. For each, give:

- the branch name and the one issue it closes;
- the code it changes: `file:line` at the pinned commit for the next hop only;
  name the function for later hops, since lines move;
- **the number it moves**, in score terms. Example: "A-105: 13 of 13 tags
  placed, today 8 placed and 5 refused". If a hop moves no number the score
  holds, it's a plain PR. That's fine; say so instead of claiming it;
- where a user would **see it** (a panel, a lint rule, a badge), not only a
  test.

Order hops so each one lands alone. End with the **visible feature**, the thing
a user notices (for example, a count badge on every sheet that reaches 0).

**Write a stop rule.** Say when the movement is done. If some findings are
missing features or other people's lanes, the target is the rest, not 0.

## 4. Rules of play

- **Ownership comment before the build.** On every issue in the thread you
  didn't file, post a short note or claim through the repo's own mechanism
  before you write code. Agents build faster than people answer, so the order
  has to be deliberate.
- **A movement owns no issues.** Each hop claims its one issue, within the
  repo's claim limit, when it starts.
- **Respect the PR cap.** Keep prep on your fork. Keep one queue across all
  your movements, in one place, and point each strategy doc at it.
- **Nothing gets built that won't land.** Every branch in the queue has a
  landing slot, the thing it waits on, and what it still needs before it goes
  up. A branch with no slot doesn't start. Work that is never meant for main
  (demos, experiments) is listed as such, so nobody mistakes it for stranded
  work. With several agents, this list is what keeps them from building beside
  each other.
- **Read the live PR before you fix it.** Fetch, then read the PR's current
  head and its open review threads before applying a fix. Another seat may
  already have pushed one, and a fix written on a stale tip is wasted.
  Resolve a thread only with evidence from the exact head that fixes it.
- **Shared numbers have one owner.** If two movements count the same finding,
  name the owner in both docs. The other movement reads that number and
  doesn't write it.
- **Leave good-first issues to newcomers.** Your score can flag them, which
  makes a nice first PR for someone else.
- **Review, don't duplicate.** If someone already has a PR on a hop, review
  theirs. If a reporter already has the fix, hand them the claim.
- **Building with a collaborator.** Keep the contract in one issue thread.
  Before anyone changes a schema, write a short map there: what the code
  already stores, what the new work needs, and what is missing. Give the
  collaborator a first piece that needs no schema change, on top of something
  already landed or in review.
- **Decisions.** Follow the repo's contribution rules first. Where they ask for
  an issue before a change, the issue is hop zero: say what you'll build, then
  start. Don't wait for an answer on choices you can undo. Never skip the issue
  for a stored format, a schema, a public API or a default users will see.
- **Run the whole test folder** of every package a hop touches, not only the
  new tests.
- **Prove "no regressions".** When a fix moves things around, add a test that
  the new behaviour is a superset of the old (nothing that used to work got
  dropped).
- **Label every number.** Say whether it was ran, sampled, or is a design
  target.
- **Say how it fails.** Name two or three ways the score could lie, or the
  movement could collide with other work. Put them in the strategy doc.

## 5. A big branch that went stale: rebuild it in slices

If a long-running branch conflicts with main, don't rebase all of it. Find the
earliest step that stands on its own, take the code as it was at that step, and
port it onto current main. Bring forward only the later fixes that apply to
that step. Each later step becomes its own slice and PR, on top of the one
before. Check first which later commits touched the step's own files; often it
is very few.

## 6. The strategy doc and the score log

Use `TEMPLATE.md` next to this file. Keep it in the repo or fork as
`STRATEGY-<NAME>-<DATE>.md`, and edit it in place; never append a new copy.

Don't copy branch tips into the doc: they go stale in minutes. Keep a **score
log** instead, one line per hop as it lands: hop, PR, the number before and
after, and whether it ran. Put the command that prints your branches' state in
the doc, so anyone can get the live picture from Git.

Each PR must make sense on its own. Say in one line which score it moves and
by how much, and link the score's test. Link the strategy doc only if the
maintainers want it.
