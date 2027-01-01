"""Create missing search.jsonl and domain search.py for Atlas-owned families.

The script never overwrites an existing parameter file. It excludes the
interval, Gaussian line, literature and domains absent from the family.
"""
from pathlib import Path

from family_search import DOMAINS
from rule_paths import ATLAS_FOLDERS, domain_directory, domain_directories

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "rules"
WRAPPER = '''"""Run one bounded search in this Atlas family and domain."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "tools"))
    from domain_search import main

    sys.exit(main(Path(__file__).resolve().parent))
'''
EMPTY = ""


def main():
    count = 0
    for family, relative in sorted(ATLAS_FOLDERS.items()):
        home = RULES / relative
        if not (home / "family.json").is_file():
            continue
        domains = set(DOMAINS.get(family, ()))
        domains.update(d for d, folder in domain_directories(RULES, family) if any(folder.glob("CA-*.json")))
        for domain in sorted(domains - {"interval", "line_gauss"}):
            folder = domain_directory(RULES, family, domain)
            if not folder.is_relative_to(home):
                continue
            folder.mkdir(parents=True, exist_ok=True)
            for name, text in (("search.py", WRAPPER), ("search.jsonl", EMPTY)):
                path = folder / name
                if not path.exists():
                    path.write_text(text, encoding="utf8")
                    count += 1
    print(f"Created {count} missing domain search files")


if __name__ == "__main__":
    main()
