# <Name>: <one sentence a user cares about> (strategy, <date>)

**The idea:** <two or three sentences: what the system already knows, and the promise this movement makes.>

**Why now:**
- **Demand:** <what users asked for, ranked>
- **Open issues it explains:** <#n: one line each, with status: open / your draft / someone else's PR / good-first, left for newcomers>
- **Roadmap or register items it advances (if the project keeps one):** <ids>
- **Owned by others (review, don't duplicate):** <claimed issues and open PRs, with authors>

## The score

`<check function or command>` returns findings of these kinds. Each one names where it is.

| kind | the problem shows when… | issues |
|---|---|---|
| <kind> | <plain-language symptom> | #n |

**Pinned commit:** `<sha>`. **Rerun:** `<commands>`

**Baseline (<date>, ran):** <numbers, with noise split from signal>. Negative control: <what was broken on purpose and caught>. Not covered by the showcase: <issues, and the probes used instead>. Held by a ratchet test: it may only go down.

## The hops

- **P0. <score + baseline>** (branch `<name>`). <what it gives>.
- **P1. <hop>** (branch `<name>`, closes #n). Changes: `<file:line>`. Target: <score terms>. Seen in: <surface>.
- **P2. …**
- **Pn. <the visible feature>.**

## Rules of play

- **PR cap (if the project has one):** <the caps; current count>. Queue for slots: <ordered list>.
- **Left for newcomers:** <issues>.
- **Others' PRs:** <review these instead of duplicating>.

## How this movement fails

1. <a way the score could lie>
2. <a way it could collide with other work>
3. <a way the fix could be wrong in the field>

## Prepped (update in place as hops land)

- [ ] **P0:** <branch, commit, numbers, what's left before PR>
- [ ] **P1:** …
