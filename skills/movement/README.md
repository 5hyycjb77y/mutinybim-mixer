# Movements: one score, then small PRs that move it

Give your coding agent a way to plan contribution work as **one idea, one measured score, and a short run of small PRs**, instead of one-off PRs. The score lands first, as a test; each PR after it lowers a number the score holds.

- `SKILL.md`: the method (host rules first, find the thread, build and land the score, plan the hops, rules of play, rebuilding a stale branch in slices).
- `TEMPLATE.md`: the strategy doc your agent fills in.
- `EXAMPLE-PRINT-PROOF.md`: a real one, MutinyBIM's Print Proof (9 Dec 2026), filled in from the template.

This is an early method: it has run for a few days on one repo. Treat its claims as things to measure on yours.

## Install

- **Claude Code:** copy this `movement/` folder to `~/.claude/skills/` (or `.claude/skills/` in a repo). Then ask: "plan a movement for this repo" or `/movement`.
- **Codex, Gemini and other agents:** put the folder in the repo and add one line to `AGENTS.md`: "When planning contribution work, follow movement/SKILL.md."

## Try it

> Read CONTRIBUTING and AGENTS first. Then read the open issues, the roadmap and recent discussions. Find one thread that explains several issues, and write a movement strategy doc from movement/TEMPLATE.md. Build the score and the baseline first, and don't open any PRs yet.
