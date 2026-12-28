"""Physical locations of rules, independent of their stable logical family IDs.

One-dimensional rules are stored below rules/literature/1d. Families which
also hold multidimensional rules retain a single family.json and checker at
the original family root. Archived path strings can be mapped to the new
physical location without changing a rule's ID, numbers or proof.
"""
from pathlib import Path, PurePosixPath

INTERVAL_FOLDERS = {
    "newton_cotes": "newton_cotes_1722",
    "gauss_legendre": "gauss_legendre_1814",
    "gauss_lobatto": "gauss_lobatto_1852",
    "equal_weights": "equal_weights_1874",
    "clenshaw_curtis": "clenshaw_curtis_1960",
    "gauss_kronrod": "gauss_kronrod_1964",
    "patterson_1968": "patterson_1968",
    "theoretical_weights": "theoretical_weights_2026",
}
INTERVAL_IDS = {folder: family for family, folder in INTERVAL_FOLDERS.items()}


def interval_root(rules):
    return Path(rules) / "literature" / "1d"


def family_directory(rules, family):
    root = Path(rules) / family
    if root.is_dir() or family not in INTERVAL_FOLDERS:
        return root
    return interval_root(rules) / INTERVAL_FOLDERS[family]


def domain_directory(rules, family, domain):
    if domain == "interval" and family in INTERVAL_FOLDERS:
        nested = interval_root(rules) / INTERVAL_FOLDERS[family] / domain
        old = Path(rules) / family / domain
        if nested.is_dir() or not old.is_dir():
            return nested
        # Isolated fixtures and historical checkouts still use the old layout.
        return old
    return family_directory(rules, family) / domain


def family_directories(rules):
    """Yield (logical family ID, metadata directory), not storage categories."""
    rules = Path(rules)
    dirs = {p.name: p for p in rules.iterdir() if p.is_dir() and (p.name != "literature" or (p/"family.json").is_file())}
    nested = interval_root(rules)
    if nested.is_dir():
        for path in nested.iterdir():
            if not path.is_dir():
                continue
            family = INTERVAL_IDS.get(path.name, path.name)
            if (path / "family.json").is_file() or family not in dirs:
                if family in dirs:
                    raise ValueError(f"duplicate metadata directory for {family}")
                dirs[family] = path
    return sorted(dirs.items())


def domain_directories(rules, family):
    folder = family_directory(rules, family)
    dirs = {p.name: p for p in folder.iterdir() if p.is_dir()}
    if family in INTERVAL_FOLDERS:
        nested = interval_root(rules) / INTERVAL_FOLDERS[family] / "interval"
        if nested.is_dir():
            if "interval" in dirs and dirs["interval"] != nested:
                raise ValueError(f"duplicate interval directories for {family}")
            dirs["interval"] = nested
    return sorted(dirs.items())


def rule_files(rules, suffix=".json"):
    for family, _ in family_directories(rules):
        for _, directory in domain_directories(rules, family):
            yield from sorted(directory.glob("*" + suffix))


def family_rule_files(rules, family, suffix=".json"):
    for _, directory in domain_directories(rules, family):
        yield from sorted(directory.glob("*" + suffix))


def path_identity(path):
    """Return logical (family, domain, name) for canonical old or new rule paths."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    if len(parts) == 4 and parts[0] == "rules":
        return parts[1], parts[2], parts[3]
    if (len(parts) == 6 and parts[:3] == ("rules", "literature", "1d")
            and parts[3] in INTERVAL_IDS and parts[4] == "interval"):
        return INTERVAL_IDS[parts[3]], parts[4], parts[5]
    raise ValueError(f"not a canonical rule path: {path}")


def relocated_rule_path(path):
    family, domain, name = path_identity(path)
    if domain == "interval" and family in INTERVAL_FOLDERS:
        return str(PurePosixPath("rules", "literature", "1d", INTERVAL_FOLDERS[family], domain, name))
    return str(PurePosixPath(path))
