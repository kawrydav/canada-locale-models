"""The settings of each challenge, from challenges.toml."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path=ROOT / "challenges.toml"):
    """{name: settings}, where each challenge also carries the settings shared by both."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    shared = {k: v for k, v in raw.items() if not isinstance(v, dict)}
    return {k: {**shared, **v, "name": k} for k, v in raw.items() if isinstance(v, dict)}
