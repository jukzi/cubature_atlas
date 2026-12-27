# Contributing

The maintainer owns `main`. All other changes, including those made by AI agents, arrive as pull requests and are merged only when the automatic check passes and the maintainer has reviewed them. Exception: a pull request from a branch of this repository by the maintainer (or the automatic searches) that only adds new rule files or improves existing ones (fewer nodes, or the same number of nodes and a smaller sum of the squared weights than on `main`), each with its `.proof` file, possibly deleting superseded rule files, is merged automatically by rebase once the build, the check and the interval proofs passed (`.github/workflows/auto-merge-rules.yml`; the label `no-auto-merge` prevents it).

## Workflow

1. Branch from the latest `main` (`ai/<topic>` for AI agents, any name otherwise).
2. Open a ready-for-review pull request directly against `main` for each improvement, e.g. "tetrahedron degree 21: 509 → 505 nodes".
3. Rule pull requests contain only rule files (`.json`, `.proof`); code and Markdown go into a separate pull request, and rules are never added to a pull request that is already open. Propose only the rule file (`rules/<family>/<domain>/<id>.json`). Optionally run `python tools/build_atlas.py --base origin/main --changed --numerical-only` locally for a fast numerical check (or without `--numerical-only` if you also generated `.proof` locally).
4. Open the pull request. In CI, `.github/workflows/rigorous.yml` (`tools/prepare_pr_rules.py`) runs a fast numerical check first. If the proposed rule satisfies the moment equations numerically, CI minimises the rule (`tools/minimize_l2.py`, for atlas rules), computes the interval proof (`tools/verify_rigorous.py --strict`), and pushes a commit on top of the pull request branch updating the rule and adding `<id>.proof` (for branches in this repository; fork pull requests receive the updates as a workflow artifact). Once that commit is pushed, all checks run on the final commit and a live preview is published at `https://jukzi.github.io/cubature_atlas/pr-preview/pr-<number>/`. The link appears as a comment in the pull request; the preview is removed when the pull request is closed or merged.
5. After the merge, the website updates automatically.

## Rules for rule files

- One rule per file, in `rules/<family>/<domain>/<id>.json`. See [DEVELOPMENT.md](DEVELOPMENT.md) for the format and the id scheme.
- **Overwrite a rule only if the new one is better:** fewer nodes always wins; with the same number of nodes the smaller sum of the squared weights wins (the quantity that CI minimises with `tools/minimize_l2.py`, so compare after that step); only if the sums are equal, symmetric instead of unsymmetric, larger weights and a larger distance of the nodes to the boundary decide. Otherwise a rule is a new file with a new id; the old one stays and the page shows the best one automatically.
- Do not store "best known" flags. They are computed.
- Store at least 15 significant digits. The check requires all monomial moments to be correct to 1e-11 per volume.
- `quality` must match the data (PI, PO, NI, NO), and the family's `quality` if the family sets one.
- **Every rule needs a proof.** CI verifies literature families without writing files or merging their pull requests automatically. Submit their matching proof files, symmetry and proven status together with the rules. For other families on pull requests from branches of this repository, CI generates `<id>.proof` automatically after the fast numerical check and L2 minimisation, and sets `"status": "proven"` and `"symmetry"` in a follow-up commit on the pull request. You can also run the proof locally with `python tools/verify_rigorous.py --strict --save <rule files>`. The build fails for any rule without a proof of exactly its numbers; there are no exceptions, and a rule that cannot be proven is not added.
- Floating-point checks (moment residuals, the Newton–Kantorovich test in `code/`) are useful during the search but are not proofs. Store their result as `"numerical_check"`, never as "certificate".
- Fill in `origin`, `method` and `author`. AI-generated rules say so in `author`.
- **Make a found rule reproducible.** Give a new rule with `origin` `"found"` the field `"reproduce": {"script": "code/<program>.py", "seed": 12345, "command": "python code/<program>.py ..."}`. The script belongs in this repository (open a separate pull request for new code and link it from the rule pull request; do not wait for its merge), `seed` is the integer (or the list of integers) that starts the search which found the rule, and `command` is the call that was used (with the batch index or starting point if the seed alone does not select it). The build does not check or require the field. It only gives an idea of how the rule was found: exact reproducibility is not required, and programs are not made bit-identical for it. Rules taken from elsewhere state their source and license in `origin` and `method`.

## Literature

`literature.md` lists the literature on the topic in three sections: used in the atlas, tried but not worthwhile, not used yet. Document any publication used, tested or found in the accompanying code or documentation pull request (right section, sorted by date, with link and abstract, in English). Check each reference against its DOI or arXiv page; never invent a citation. The note of an entry says only how the work is used in the atlas; it does not compare the numbers of the work with atlas rules and does not say where a file came from or how much of the text was read. The bibliography of the website (`content/references.json`) is sorted by year, oldest first, undated entries last: after adding an entry run `python tools/sort_references.py` (it renumbers all citations), then `python tools/build_atlas.py --sync-hashes`; the build refuses an unsorted list. In the literature column N_Lit the earliest publication that reached a node count is credited.

## Translations

English texts are the source (`i18n/en.json`, `content/en/`). If you change an English text, update the German one in the same pull request (`i18n/de.json`, `content/de/`) and then run `python tools/build_atlas.py --sync-hashes`. Do not run `--sync-hashes` without actually updating the translation. Russian (`i18n/ru.json`, `content/ru/`) and Chinese in simplified script (`i18n/zh.json`, `content/zh/`) are optional: a missing or outdated text only produces a warning and the page shows the English text; after translating, run `python tools/build_atlas.py --sync-hashes ru` (or `zh`).

## Commit messages

Commits made with AI assistance carry a trailer, e.g. `Co-Authored-By: Claude <noreply@anthropic.com>`. `git log --grep` then gives the record of AI involvement that is needed for publications.
