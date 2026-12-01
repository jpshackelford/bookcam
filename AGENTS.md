# bookcam

Monorepo. `client/` is the Mac scanner (`pageturn`). `server/` is the server. Plan: issue #5.

## Commands

- Client: `cd client && uv sync --extra dev && uv run pytest` (about 3 minutes; add `--extra macos` on a Mac).
- Server: `cd server && uv sync && uv run pytest && uv run ruff check . && uv run ruff format --check .`

## Commits and releases

- Use Conventional Commits for every commit that reaches `main`: `feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `test:`, `build:`, `ci:`, `chore:`. Add `!` or a `BREAKING CHANGE:` footer for a breaking change.
- Merge pull requests with **squash**. The PR title becomes the commit message, and `pr-title.yml` checks it. A merge commit also works, but then every commit in the branch must be conventional.
- Release Please opens one release PR per component (`client`, `server`) after releasable commits land on `main`. It picks the component from the files a commit touches, not from the commit scope. Merging the release PR creates the tag (`client-vX.Y.Z`, `server-vX.Y.Z`) and the GitHub release. Never edit versions or `CHANGELOG.md` by hand.
- Versions stay below 1.0 for now: `feat` bumps minor, `fix` bumps patch, a breaking change bumps minor.
- The required check is `CI passed`. It stays green when a component has no changes.

## Branches and stacks

- Dependent server work is one GitHub stack (trunk `main`): each PR targets the branch of the PR below it. A stack is a straight line, so never open a second PR on a branch that already has one; add a new layer on top. See the stack map on any PR in it.
- Work that needs nothing unmerged (client, CI, docs) gets its own PR or its own stack from `main`.
- Add a PR to a stack on the website (**Add to stack**), with `gh stack` (needs gh 2.90 or later), or with `POST /repos/{owner}/{repo}/stacks/{n}/add` (`pull_requests`: new PR numbers, bottom first).
- After changing a lower branch, rebase the layers above (**Rebase stack**, or `gh stack rebase` then `gh stack push`). Merging needs a linear stack.
- `gh stack` tracks stacks in `.git/gh-stack` (adopt one with `gh stack checkout <stack number>`). It rebases branches checked out in other worktrees, but stops if any of them has uncommitted or untracked files.
- Merge from the bottom up. Merging a PR also merges every PR below it, each as its own squashed commit, and the PRs above move to `main`. To merge through the API, use the async merge endpoint (`PUT .../pulls/{n}/merge-async`); the old merge endpoint does not support stacks.

## Easy to break

- `release-please-config.json` lists each package by directory. Rename a directory, the package, or `uv.lock` handling and update the config and `.release-please-manifest.json` in the same PR. Also update the path filters in `.github/workflows/ci.yml`.
- `uv.lock` records the project's own version. The config bumps it with `extra-files`. If the lockfile goes stale, `uv sync --locked` fails in CI.
- Release PRs are opened with `GITHUB_TOKEN`, so GitHub does not run CI on them. CI runs on `main` after the merge. Branch protection that requires `CI passed` on the release PR needs a PAT or GitHub App token in the release workflow.
- Server rules (migrations, permissions, security conventions) live in issue #5. Existing server notes are in `server/AGENTS.md`.
- Server schema changes: see `server/docs/migrations.md` for how to write an Alembic migration.
