import os
import sys
from pathlib import Path

import pooch

from magnesia.data._data import _DATA_DIR

ROOT = Path(__file__).parents[1]
BUILD_DIR = ROOT / "build" / "index"
REGISTRY = _DATA_DIR.joinpath("registry.txt")
REPO = os.environ.get("GITHUB_REPOSITORY", "OWNER/magnesia")


def read_registry() -> dict[str, str]:
    if not REGISTRY.exists():
        return {}
    entries = {}
    for line in REGISTRY.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, known_hash, *_url = line.split()
            entries[name] = known_hash
    return entries



if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Specify tag")
        sys.exit(-1)
    tag = sys.argv[1]
    built = sorted(BUILD_DIR.glob("*.csv.gz"))
    if not built:
        sys.exit(f"No built files in {BUILD_DIR}")

    new = {p.name: f"sha256:{pooch.file_hash(str(p))}" for p in built}
    old = read_registry()

    if new == old:
        print("Index unchanged; registry left as-is.")
    else:
        for name in sorted(new.keys() | old.keys()):
            if new.get(name) != old.get(name):
                print(f"changed: {name}")

        url = f"https://github.com/{REPO}/releases/download/{tag}"
        lines = [f"{name} {h} {url}/{name}" for name, h in new.items()]
        REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        REGISTRY.write_text("\n".join(lines) + "\n")
        print(f"Registry updated to {tag}")
