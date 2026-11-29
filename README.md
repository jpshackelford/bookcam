# bookcam

Monorepo for hands-free book scanning.

| Directory | What it is |
|-----------|------------|
| [`client/`](client/) | `pageturn`: the Python client that drives the document camera, runs OCR, and builds `book.txt` / `book.pdf`. |
| [`web/`](web/) | The website: sign in with Google, GitHub or any OIDC provider, an admin UI for providers, personal access tokens, and a device-flow CLI (`web/client`) for getting a token. |

Each component is self-contained, with its own `pyproject.toml`, lockfile, and tests. Run its commands from inside its directory:

```bash
cd client
uv sync --extra macos --extra dev
uv run pytest
uv run pageturn scan --source 0
```
