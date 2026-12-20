# Deployments

One entry per merge to `main`, newest first. Fill in the PR link after the
pull request is merged. `CHANGELOG.md` says what changed for someone using
the project; this file says which branch brought which commits in and when.

How to add an entry:

1. Merge the branch's pull request on GitHub.
2. Copy the template below to the top of the list.
3. Fill it in from `git log --oneline main` and the PR page.
4. Commit it on the next branch (or straight to `main` if that is how you
   work) with a message like `docs: log deployment of <branch>`.

```
## YYYY-MM-DD: <branch name>

- PR: <link>
- Commits:
  - <short hash> <commit message>
- Checks: <which CI jobs ran and passed>
- Notes: <anything worth remembering, or "none">
```

---

## 2026-12-19: docs/roadmap-and-deploy-log

- PR: _add after merging_
- Commits:
  - docs: add a seven phase roadmap
  - docs: describe the Python package in the README
  - docs: start a deployment log and changelog entry
- Checks: Tests (Node)
- Notes: Documentation only.

## 2026-12-19: feat/python-core

- PR: _add after merging_
- Commits:
  - build: add the sdcar Python package skeleton
  - feat(python): port lerp and segment intersection
  - feat(python): port the neural network
  - feat(python): port the ray sensor
  - ci: run pytest and ruff on Python changes
- Checks: Tests (Node), Python 3.10 to 3.13
- Notes: First Python code in the repo. Network output checked against the
  JS version with the same random numbers.

## 2026-12-19: chore/repo-housekeeping

- PR: _add after merging_
- Commits:
  - chore: point package.json at the right repository
  - chore: ignore Python build and cache files
- Checks: Tests (Node)
- Notes: none
