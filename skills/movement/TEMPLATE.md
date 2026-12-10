# <Name>: <one sentence a user cares about> (strategy, <date>)

**The idea:** <two or three sentences: what the system already knows, and the promise this movement makes.>

**Why now:**
- **Demand:** <what users asked for, ranked, with links>
- **Open issues it explains:** <#n: one line each, with status: open / yours / someone else's PR / good-first, left for newcomers>
- **Roadmap or register items it advances (if the project keeps one):** <ids, each checked against what it says>
- **Owned by others (review, don't duplicate):** <claimed issues and open PRs, with authors>
- **Host repo rules every hop follows:** <the ready checklist from CONTRIBUTING / AGENTS: demo, docs, tests, issue-first, claim limit, PR cap>

## The score

`<check function or command>` returns findings of these kinds. Each one names where it is.

| kind | fault or need | the problem shows when… | issues |
|---|---|---|---|
| <kind> | fault | <plain-language symptom> | #n |

**Pinned commit:** `<sha>`. **Rerun:** `<commands>`

**Baseline (<date>, ran):** <numbers, faults apart from needs, noise split from signal>. Negative control: <what was broken on purpose and caught>. Not covered by the showcase: <issues, and the probes used instead>.

**Ratchet:** `<test file>`, ceilings not exact counts. Lands as P0, before any hop.

## The hops

- **P0. The score** (branch `<name>`). <what it gives>.
- **P1. <hop>** (branch `<name>`, closes #n). Changes: `<file:line at the pinned commit>`. Moves: <number, from → to>. Seen in: <surface>.
- **P2. <hop>** (closes #n). Changes: `<function name>`. Moves: <number> (or "none: a plain PR").
- **Pn. <the visible feature>.**

**Done when:** <the stop rule: which numbers reach what, and which findings are out of scope>.

## Rules of play

- **Queue:** <link to your one queue across movements>.
- **Shared numbers:** <rows another movement also counts, and who owns each>.
- **Left for newcomers:** <issues>.
- **Others' PRs:** <review these instead of duplicating>.

## How this movement fails

1. <a way the score could lie>
2. <a way it could collide with other work>
3. <a way the fix could be wrong in the field>

## Score log (one line per hop as it lands)

Branch state: `<command that prints your branches and PRs>`

| hop | PR | number | before → after | ran? |
|---|---|---|---|---|
| P0 | #n | <name> | — → <baseline> | ran |
