import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Credentials:
    server: str
    token: str


def credentials_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "authsite" / "credentials.json"


def save(creds: Credentials) -> Path:
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Create the file 0600 from the start so the token is never briefly world-readable.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(asdict(creds), fh)
    path.chmod(0o600)
    return path


def load() -> Credentials | None:
    """Environment wins over the file, which suits CI: AUTHSITE_SERVER + AUTHSITE_TOKEN."""
    server, token = os.environ.get("AUTHSITE_SERVER"), os.environ.get("AUTHSITE_TOKEN")
    if server and token:
        return Credentials(server.rstrip("/"), token)
    path = credentials_path()
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return Credentials(data["server"], data["token"])


def delete() -> bool:
    path = credentials_path()
    if path.exists():
        path.unlink()
        return True
    return False
