# bookcam

Monorepo for hands-free book scanning.

| Directory | What it is |
|-----------|------------|
| [`client/`](client/) | `pageturn`: the Python client that drives the document camera, runs OCR, and builds `book.txt` / `book.pdf`. |
| [`server/`](server/) | The bookcam server: sign in with Google, GitHub or any OIDC provider, an admin UI for providers, personal access tokens, and a device-flow CLI (`server/client`) for getting a token. |

Each component is self-contained, with its own `pyproject.toml`, lockfile, and tests. Run its commands from inside its directory:

```bash
cd client
uv sync --extra macos --extra dev
uv run pytest
uv run pageturn scan --source 0
```

## Contributing and releases

Pull requests need a [Conventional Commit](https://www.conventionalcommits.org/) title, for example `feat: add library invites`. Merge with squash. [Release Please](https://github.com/googleapis/release-please) then opens a release PR for each component (`client`, `server`) and tags the release when you merge it. See [AGENTS.md](AGENTS.md) for the details.
