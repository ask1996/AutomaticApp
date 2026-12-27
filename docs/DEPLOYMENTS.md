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

## 2026-12-20: feat/estimation-and-planning

- PR: _add after merging_
- Commits:
  - feat(fusion): Kalman filter and GPS/IMU extended Kalman filter
  - feat(planning): A* on an occupancy grid, smoothing and speed profile
  - feat(examples): plan, estimate and track demo, with module docs
- Checks: Python 3.10 to 3.13
- Notes: needs feat/vehicle-control merged first (the filters and the
  planner use `sdcar.control.path`).

## 2026-12-20: feat/vehicle-control

- PR: _add after merging_
- Commits:
  - feat(control): reference path and kinematic bicycle model
  - feat(control): PID, pure pursuit and Stanley controllers
- Checks: Python 3.10 to 3.13
- Notes: none

## 2026-12-20: feat/headless-training

- PR: _add after merging_
- Commits:
  - feat(training): port the genetic algorithm
  - feat(training): headless trainer with JSON configs and an sdcar command
- Checks: Python 3.10 to 3.13
- Notes: changes `python/pyproject.toml` (adds the `sdcar` command), so
  run `pip install -e ".[dev]"` again after pulling.

## 2026-12-20: feat/headless-sim

- PR: _add after merging_
- Commits:
  - feat(sim): port seeded random numbers, road and car physics
  - feat(sim): port the endless traffic generator
  - feat(sim): headless benchmark that matches the browser's scores
- Checks: Python 3.10 to 3.13
- Notes: parity with the browser is checked against
  `python/tests/fixtures/js_parity.json`. Regenerate it with
  `node python/tools/make_parity_fixture.js` if `src/core` changes.

## 2026-12-19: docs/roadmap-and-deploy-log

- PR: https://github.com/ask1996/AutomaticApp/pull/6
- Commits:
  - 6c294db adding next roadmap and deployment documentation
- Checks: Tests (Node)
- Notes: Documentation only.

## 2026-12-19: feat/python-core

- PRs: https://github.com/ask1996/AutomaticApp/pull/3,
  https://github.com/ask1996/AutomaticApp/pull/4,
  https://github.com/ask1996/AutomaticApp/pull/5
- Commits:
  - 512179a Add python package skeleton
  - 0a0313a port lerp and segment intersection
  - c4e0a22 Adding nueral network and ray sensor
  - 4267780 fix: rename _init_.py to __init__.py
- Checks: Tests (Node), Python 3.10 to 3.13
- Notes: merged in three PRs from the same branch. `_init_.py` had to be
  renamed; `python/tests/test_layout.py` (added with feat/headless-sim)
  now catches that mistake.

## 2026-12-19: chore/repo-housekeeping

- PR: https://github.com/ask1996/AutomaticApp/pull/2
- Commits:
  - 816ff74 chore: point package.json at the renamed repository
  - 9d73f8a ignore python build and cache files
- Checks: Tests (Node)
- Notes: none
