"""Physical rule storage, independent of stable logical family IDs.

Published families live in intrinsic-dimension folders (the sphere is 2D).
A family spanning dimensions keeps exactly one metadata/checker directory.
Historical flat paths continue to identify the same rule and proof.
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

# Explicit migration aliases for existing families; the files, not these
# aliases, determine which rule degrees are available.
LITERATURE_HOMES = {
    "kuperberg_2006": "4d",
    "stroud_1964": "3d",
    "sawa_xu_2014": "4d",
    "grundmann_moller_1978": "4d",
    "slobodkins_tausch_2023": "2d",
    "albrecht_collatz_1958": "2d",
    "chuluunbaatar_2022": "2d",
    "diallo_worku_2026": "2d",
    "festa_sommariva_2012": "2d",
    "franke_1971": "2d",
    "frontin_2021": "4d",
    "gauss_legendre": "1d",
    "jaskowiec_sukumar_2020": "3d",
    "jaskowiec_sukumar_2020_nonsym": "3d",
    "jaskowiec_sukumar_2021": "3d",
    "jaskowiec_sukumar_2021_nonsym": "3d",
    "konyaev_1977": "3d",
    "lebedev_laikov_1999": "2d",
    "omelyan_solovyan_2006": "2d",
    "papanicolopulos_2015": "2d",
    "papanicolopulos_2016": "2d",
    "papanicolopulos_asymmetric_2016": "2d",
    "piessens_haegemans_1975": "2d",
    "pinkse_2026": "2d",
    "polyhedra_nonsymmetric": "2d",
    "polyhedra_symmetric": "2d",
    "rabinowitz_richter_1969": "2d",
    "shukla_2026": "4d",
    "stroud_1971": "3d",
    "stroud_lether_1971": "2d",
    "takaki_2022": "2d",
    "taylor_2008": "2d",
    "vandergalien_2026": "3d",
    "vanzandt_2019": "2d",
    "wandzura_xiao_2003": "2d",
    "williams_2020": "4d",
    "witherden_vincent_2015": "2d",
    "womersley_2018": "2d",
    "worku_hicken_zingg_2024": "2d",
    "xiao_gimbutas_2010": "2d",
}

# Physical Atlas-family folder names do not change logical family IDs.
ATLAS_FOLDERS = {
    "boundary_collocated": "atlas/sym/boundary_collocated",
    "boundary_collocated_recursive": "atlas/sym/recursive_collocated",
    "equal_weights": "atlas/asym/equal_weights",
    "minimal_fully_symmetric": "atlas/sym/PI",
    "minimal_pointcount_for_degree_n_NI": "atlas/asym/NI",
    "minimal_pointcount_for_degree_n_NO": "atlas/asym/NO",
    "minimal_pointcount_for_degree_n_PI": "atlas/asym/PI",
    "minimal_pointcount_for_degree_n_PO": "atlas/asym/PO",
    "theoretical_weights": "atlas/asym/theoretical_weights",
}
ATLAS_IDS = {folder: family for family, folder in ATLAS_FOLDERS.items()}
ATLAS_IDS["atlas/boundary_collocated"] = "boundary_collocated"  # interim migration path


INTRINSIC_DIMENSION = {
    "interval": "1d", "triangle": "2d", "square": "2d", "disk": "2d", "sphere": "2d",
    "tetra": "3d", "cube": "3d", "pyramid": "3d", "prism": "3d", "ball": "3d",
    "tesseract": "4d", "pentatope": "4d",
}
DIMENSIONS = ("1d", "2d", "3d", "4d")


def interval_root(rules):
    return Path(rules) / "literature" / "1d"


def literature_slug(family):
    return INTERVAL_FOLDERS.get(family, family)


def family_directory(rules, family):
    rules = Path(rules)
    root = rules / family
    if family in ATLAS_FOLDERS:
        canonical = rules / ATLAS_FOLDERS[family]
        # A local search may have recreated the old flat directory after a
        # git pull. It must not shadow the relocated family or its rules.
        if (canonical / "family.json").is_file() or not root.is_dir():
            return canonical
        # Historical checkouts and isolated fixtures still use flat storage.
        return root
    slug = literature_slug(family)
    for dim in DIMENSIONS:
        path = rules / "literature" / dim / slug
        if (path / "family.json").is_file():
            return path
    if root.is_dir():
        return root
    if family in LITERATURE_HOMES:
        return rules / "literature" / LITERATURE_HOMES[family] / slug
    if family in INTERVAL_FOLDERS:
        return interval_root(rules) / slug
    return root


def domain_directory(rules, family, domain):
    rules = Path(rules)
    old = rules / family / domain
    dim = INTRINSIC_DIMENSION.get(domain)
    folder = family_directory(rules, family)
    if dim:
        # Atlas multidimensional destinations belong only to their selected
        # metadata directory, even when an old flat family still exists.
        if family in ATLAS_FOLDERS and domain != "interval":
            return folder / domain
        nested = rules / "literature" / dim / literature_slug(family) / domain
        if nested.is_dir():
            return nested
        # Older checkouts and isolated fixtures may have the original layout.
        if folder == rules / family and folder.is_dir() and (domain != "interval" or old.is_dir()):
            return old
        if ((domain == "interval" and family in INTERVAL_FOLDERS)
                or (dim != "1d" and (family in LITERATURE_HOMES or folder.parent.name in DIMENSIONS))):
            return nested
    return folder / domain


def family_directories(rules):
    """Yield (logical family ID, unique metadata directory).

    A relocated family takes precedence over obsolete flat local folders.
    No obsolete files are modified or removed.
    """
    rules = Path(rules)
    dirs = {p.name: p for p in rules.iterdir()
            if p.is_dir() and (p.name not in ("literature", "atlas") or (p / "family.json").is_file())}
    for family, rel in ATLAS_FOLDERS.items():
        path = rules / rel
        if (path / "family.json").is_file():
            dirs[family] = path
    for dim in DIMENSIONS:
        root = rules / "literature" / dim
        if not root.is_dir():
            continue
        for path in root.iterdir():
            if not (path / "family.json").is_file():
                continue
            family = INTERVAL_IDS.get(path.name, path.name)
            if family in dirs and dirs[family] != rules / family:
                raise ValueError(f"duplicate metadata directory for {family}")
            dirs[family] = path
    return sorted(dirs.items())


def domain_directories(rules, family):
    rules = Path(rules)
    folder = family_directory(rules, family)
    dirs = {p.name: p for p in folder.iterdir() if p.is_dir() and p.name != "__pycache__"}
    slug = literature_slug(family)
    for dim in DIMENSIONS:
        root = rules / "literature" / dim / slug
        if not root.is_dir():
            continue
        for path in root.iterdir():
            if not path.is_dir() or path.name == "__pycache__":
                continue
            if INTRINSIC_DIMENSION.get(path.name) != dim:
                raise ValueError(f"wrong intrinsic dimension: {path}")
            if path.name in dirs and dirs[path.name] != path:
                raise ValueError(f"duplicate domain directories for {family}/{path.name}")
            dirs[path.name] = path
    return sorted(dirs.items())


def domain_rule_files(rules, domain, pattern="CA-*.json"):
    """Read both current and legacy layouts, including isolated fixtures."""
    rules = Path(rules)
    paths = list(rules.glob(f"*/{domain}/{pattern}"))
    paths.extend(rules.glob(f"literature/*d/*/{domain}/{pattern}"))
    paths.extend(rules.glob(f"atlas/*/{domain}/{pattern}"))
    paths.extend(rules.glob(f"atlas/*/*/{domain}/{pattern}"))
    # Do not let stale local rule files become canonical warm starts or
    # point-count bounds. Historical flat layouts remain readable when they
    # really are the selected layout.
    selected = []
    directories = {}
    for path in set(paths):
        try:
            family, actual_domain, _ = path_identity("rules/" + path.relative_to(rules).as_posix())
        except ValueError:
            continue
        if actual_domain != domain:
            continue
        if family not in directories:
            directories[family] = domain_directory(rules, family, domain)
        if path.parent == directories[family]:
            selected.append(path)
    return sorted(selected)


def rule_files(rules, suffix=".json"):
    for family, _ in family_directories(rules):
        yield from family_rule_files(rules, family, suffix)


def family_rule_files(rules, family, suffix=".json"):
    for _, directory in domain_directories(rules, family):
        yield from sorted(directory.glob("*" + suffix))


def path_identity(path):
    """Return logical (family, domain, name), validating nested dimension."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    if len(parts) == 4 and parts[0] == "rules" and parts[1] not in ("atlas", "literature"):
        return parts[1], parts[2], parts[3]
    if len(parts) in (5, 6) and parts[:2] == ("rules", "atlas"):
        folder = "/".join(parts[1:-2])
        if folder in ATLAS_IDS and parts[-2] in INTRINSIC_DIMENSION:
            return ATLAS_IDS[folder], parts[-2], parts[-1]
    if len(parts) == 6 and parts[:2] == ("rules", "literature"):
        dim, slug, domain, name = parts[2:]
        family = INTERVAL_IDS.get(slug, slug)
        if (INTRINSIC_DIMENSION.get(domain) == dim
                and ((dim == "1d" and slug in INTERVAL_IDS)
                     or (dim != "1d" and literature_slug(family) == slug))):
            return family, domain, name
    raise ValueError(f"not a canonical rule path: {path}")


def relocated_rule_path(path):
    family, domain, name = path_identity(path)
    dim = INTRINSIC_DIMENSION.get(domain)
    if dim and ((dim == "1d" and family in INTERVAL_FOLDERS)
                or (dim != "1d" and family in LITERATURE_HOMES)):
        return str(PurePosixPath("rules", "literature", dim, literature_slug(family), domain, name))
    if family in ATLAS_FOLDERS:
        return str(PurePosixPath("rules", ATLAS_FOLDERS[family], domain, name))
    return str(PurePosixPath(path))


def legacy_rule_path(path):
    family, domain, name = path_identity(path)
    return str(PurePosixPath("rules", family, domain, name))
