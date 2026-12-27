# Search prompt for AI agents

A prompt for an AI agent (or a person) that searches for better rules in the Cubature Atlas. This file holds what every search needs. What worked and what failed is kept per domain; read this file, the notes of your domain and, if you use or change the generic solver, the solver notes:

| File | Content |
|---|---|
| [search_notes/triangle.md](search_notes/triangle.md) | Triangle |
| [search_notes/square.md](search_notes/square.md) | Square |
| [search_notes/tetrahedron.md](search_notes/tetrahedron.md) | Tetrahedron |
| [search_notes/cube.md](search_notes/cube.md) | Cube |
| [search_notes/pyramid.md](search_notes/pyramid.md) | Square pyramid |
| [search_notes/solver.md](search_notes/solver.md) | All domains: `cubature_generic.py`, moment continuation, maps, coordinates, stopping rules, L2 minimisation |

Numbers in these files (rule counts, node counts, ids, residuals) are examples from earlier sessions: re-check every one against the current atlas before relying on it, and name its source when you quote it. The notes are condensed. The long version with timings, seeds and log names is in git: `git show 27e5ec0:SEARCH_PROMPT.md` (a shallow clone first needs `git fetch --depth 1 origin 27e5ec0ef8f0f8077637dd52d120fa5e134ce7e0`).

## Quick start

1. Read README.md, CONTRIBUTING.md, DEVELOPMENT.md, AGENTS.md and code/README.md, then check `nproc`, `free -g`, whether the shell has network access, and `uptime`.
2. Fetch `origin/main`, run `python tools/state_table.py` and pick a cell (see "Where to search").
3. Read the notes of that domain, above all "Tried without gain".
4. Calibrate: reproduce the atlas count of an easy cell from random starts with your own program.
5. Search in short runs with many different parameters (see "Persistence and reporting"); save every solution with seed and command.
6. Follow [AGENTS.md](AGENTS.md). Submit only the rule JSON in a ready-for-review PR against `main`. CI handles minimisation where applicable and generates the interval proof.
7. Write what worked and what did not into the notes of the domain, with numbers and their source.

## Task

Find rules with fewer nodes (or better rules), prove them, submit pull requests. Always keep improving code or searching rules without asking for feedback.

- Repository: https://github.com/jukzi/cubature_atlas. Never weaken a check or push to `main`.
- Force-push: never on other people's branches. On your own `ai/` branch only with `--force-with-lease`, and only if the environment allows it. If it is refused, do not ask and do not wait: push the rebased state to a new branch, open a new pull request and close the old one with a pointer.
- Goal: for a domain and degree n, fewer nodes N than the atlas (columns N_PI / N_PO). Also welcome: the same N with better quality.
- PI = all weights positive and all nodes in the closed domain. PO = weights positive, nodes may be outside; a PO rule only shows that a rule with that many nodes exists in principle.
- Counting value Z = ceil(M / (dim + 1)), the natural target: M is the number of moment equations (total degree at most n), every node brings dim + 1 unknowns. Triangle and square: M = (n+1)(n+2)/2. Tetrahedron, cube and pyramid: M = (n+1)(n+2)(n+3)/6. On square and cube a centrally symmetric rule meets the odd moments by symmetry, so there Z = min(ceil(M/(dim+1)), ceil(2E/(dim+1))) with E = sum over even j <= n of C(j + dim - 1, dim - 1) (`tools/state_table.py`). Symmetric rules can lie below Z.
- The atlas changes all the time. Before every campaign, and again before every long run, fetch `origin/main` and run `python tools/state_table.py` (`--domain`, `--min-degree`, `--csv`) instead of copying numbers from the notes.

### Quality of a rule (what "better" means, in this order)

1. fewer nodes
2. at the same number of nodes, a smaller sum of the squared weights (what `tools/minimize_l2.py` minimises in CI, so compare the sums after that step)
3. only if the sums are equal: symmetric (C3/S3, mirror, central) instead of unsymmetric
4. then larger weights and larger distance of the nodes to the boundary

Overwrite or delete an existing rule file only if the new one is better in this sense; otherwise add a new file with a new id. Never modify a rule with `"locked": true`. Rules taken from the literature are never changed.

`tools/minimize_l2.py` runs in CI for eligible rules before the interval proof. It keeps the symmetry group exactly and needs freedom (N larger than the number of independent equations): on an isolated solution (N = Z, symmetric) it changes nothing, which is expected. It does not write a PI rule whose smallest distance to the boundary would shrink unless you pass `--allow-closer`.

## Where to search (decide from the atlas, not from habit)

- The largest gap N − Z, a cell where a PO rule has fewer nodes than the best PI rule, an unsolved cell, or a cell with only a literature count without points (`reference_data/literature_counts.json`; a count is not a rule).
- Stop spending budget where the residual plateaus (1e-2 to 1e-3 over many starts and patterns): this suggests that no such rule exists. Say so in the report instead of running on.

## Method

- Write your own program (one file in `code/`, pure Python with numpy/scipy, English comments, one statement per line). Justify every idea in a comment and measure it on a KNOWN case (time to solution before and after).
- Calibrate first: reproduce the atlas node counts of easy and medium cells from random starts before you trust a negative result on a target cell.
- Every search program writes each solution to a file (`--out`) together with seed and exact command (a `.json` sidecar with seed, start file and command per result), not only counts.
- Every rule found by a search gets a `reproduce` field (`script`, `seed`, `command`). The field is only a hint at how the rule was found; do not make programs bit-identical for it. For staged searches the field lists the whole chain of stages (group:seed in order, each stage starting from the smallest result of the one before). Do not replay old runs just to fill the field. Long LM runs round differently on different machines; that is acceptable.
- The `method` field names a shell pattern twice: absolute (points per edge) and relative ("25 -2 -3 -2 ...").
- On same-repository PRs, CI adds the interval proof. Submit the JSON alone. Never call a floating-point check a certificate or a proof.

## What worked in every domain (reuse, do not rediscover)

- Orthonormal basis (Dubiner/PKD on simplices, Legendre products on boxes) with an analytic Jacobian; monomials are too ill-conditioned.
- Own Levenberg–Marquardt instead of `scipy.optimize.least_squares(trf)`: Cholesky on the free variables, one basis evaluation per iteration, float64 on the CPU (10x on the triangle). Exact geodesic acceleration (`code/square_cheb_c4.py`, `code/cube_cheb_s6.py`) saved another factor of about 10 on the square.
- Positivity by construction (weights softplus, e^s or s^2) and nodes inside by barycentric squares or a sigmoid; never w = |s| or free weights. See [solver.md](search_notes/solver.md).
- Stop stagnating runs after a few steps and spend the time on more starts.
- Work in the symmetry-reduced system and pick the group that fits: C3 on the triangle, C4 or central on the square, A4 on the tetrahedron, S6 (odd degrees) and Td (even degrees) on the cube. With N = Z the reduced system is often square and the solution isolated: a nearby start or a "small repair" then rarely converges.
- Deterministic structured starts (shells and rings in angle coordinates, rotated lattices) beat random starts at medium and high degree. Small changes of the start constants hit different degrees, so sweep them.
- Start from a rule of higher degree: it is exact for degree n and has spare unknowns, so nodes or orbits can be removed quickly at first. The same holds for literature rules. Elimination stalls once the spare unknowns are used up.
- Delete a node or orbit in the order of the Jacobian null space (smallest scaled step that zeroes its weight) or try several small-weight nodes in parallel; the node that works is not predictable from the weight alone.
- PO search: set no lower bound on the weights (w >= 1e-5 hid solutions with weights near 1e-10), still demand w > 0 and guard against dummy nodes (weight about 1e-12) when N = Z + 1.
- PO to PI: null-space walks (`code/pull_cube_inward.py`, `code/pull_triangle_inward.py`, `code/square_pull_inward.py`) work when the family has enough spare unknowns, not at N = Z.
- A failed Krawczyk test of an older rule is worth re-checking with the current `tools/verify_rigorous.py` first; check whether the double-word pass ran at all (`SIMPLEX_DW_PAIRS`).
- Literature tables: import printed nodes with a script (see `code/import_xiao_wandzura.py`): expand the orbits, map the domain, scale the weights, check the moments. The check also finds misprints; say in the pull request what was corrected. A published count without points is not a rule.

## Open ideas

- Own Levenberg–Marquardt with the best maps (softplus weights, barycentric nodes) on the triangle cells with the largest gap N − Z: do the success rates of the `scipy` runs carry over? A two-phase run (forced-positive maps first, then the plain moment system to polish) is untested.
- Noise-start search for the unsolved cells; asymmetric search from the best symmetric near-solution; Z − 1 attempts with symmetric shells; adaptive noise amplitude per shell; the same pipeline for the square (C2/C4) and the tetrahedron; a c1 phase after the C3 phase has stalled; an iterative `--tries`/restart loop for the square elimination.
- Untested variants of a method that worked are listed as "Not tried" in the notes of each domain.

## Persistence and reporting

- The stopping criterion is a budget, not success (a target may not exist): each search runs at most 1 hour (set a timeout). Prefer many short runs: after about 30 minutes without a solution change the parameters (pattern, start, noise, map, N), unless the stagnation criterion shows it still improving. "No more ideas" does not count: derive new ones from near-solutions (which nodes move, where the residual sits, which pattern was closest).
- Start every status message with GMT+1 date and time (if available) "YYYY-MM-DD hh:mm:".
- Do not end your turn with a question or a pure status report, and do not end it while searches or proofs are running (they may die with the turn). Report in short notes about every hour and keep working after each note: what is searched and with which algorithm, the best state per degree, open proofs, open pull requests, chance of success. All numbers come from files (`git log`, the atlas, the logs), not from memory.
- Wait inside the turn (poll loops). If the session cannot continue by itself, first test whether a scheduled wake-up (`/loop`, a scheduled task, a "send later" message) is actually delivered in this session; scheduled tasks may start a fresh session without your context. Schedule a follow-up before you stop only if it works.
- Commit and push intermediate states to your branch (`ai/<topic>`). Pull requests: the program in its own pull request (with a line in `code/README.md`), opened in parallel with the rule pull request, not necessarily merged first; do not wait for merges before continuing; rule pull requests are JSON/proof only, one per proposed rule or batch, and never added to later. The description says what was computed, whether CI has proved it and what is still open. If a better proven rule exists for the same cell, close the older pull request with a pointer to the newer one.
- Never invent a citation, never state a count you have not checked. If you use a publication, extend `literature.md` as AGENTS.md describes.
- Do not start GitHub Actions search runs (`workflow_dispatch` of `auto_search.yml`, `auto_cannonball.yml`) on your own; only the maintainer does.

### Keeping the notes current

- New ideas, insights, tools and failures go into the notes of the domain (`search_notes/<domain>.md`), in a separate code or documentation pull request. Only what holds for every domain goes into this file or `search_notes/solver.md`.
- Keep an entry to one to three lines: domain, degree/N, method with the command or its settings, result; for a failure the best residual and the budget. Leave out seeds, log names, proof radii and timings of single runs: they belong in the `reproduce` field, the `.proof` file and the pull request.
- Correct or merge an existing entry instead of adding a second one, move it when its status changes, and delete what a newer result has replaced.

## Environment notes

Observed in earlier sessions; verify first, they differ per session.

- Earlier sessions had 2 or 4 cores, 8 or 16 GB, a shallow clone, and network access only to GitHub and the package registries; the shell network may be off (then work with what is installed and say which package you did not use).
- **Background jobs may die.** In one session, processes survived only while a foreground command was running, and the machine was restarted between rounds. Start campaigns with `nohup nice -n 15`, one process per core, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`; keep a foreground poll running (test whether a long `sleep` is blocked, then poll in loops of at most the allowed time); after every restart and before every report check `uptime` and `pgrep -f <program>`. Proofs that die with a restart start from zero.
- A foreground command was limited to about 10 minutes (tool timeout 600000 ms).
- Pull requests: `gh pr create` (GraphQL) was blocked in earlier sessions; the REST API worked: `gh api repos/<owner>/<repo>/pulls -f title=... -f head=<branch> -f base=main -F body=@file`; patch a description with `gh api -X PATCH repos/.../pulls/<n>`. Try the normal way first.
- A shallow clone may track only one branch; if a hook complains about "no remote branch", add the fetch refspec for your branch and fetch it.
- Headless Chrome for website checks needs much CPU and memory; check pages at low degrees, and never while a proof is running (the proof was killed for lack of memory).
- Cloud sessions do not report when they end: push results to a branch (`ai/<name>-results-<degree>`). Keep them lean: one start block, one waiting monitor, a report of at most 10 lines, no edits to `rules/`, `tools/` or `code/` unless that is the task.
- When waiting for a log line, grep for `^solution found:`; plain "solution found" also matches "no solution found".
