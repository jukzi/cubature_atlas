"""Physical rule storage, independent of stable logical family IDs.

Published families live under dimension/domain/symmetry/source_year (S2 is 2D).
A family spanning dimensions keeps exactly one metadata/checker directory.
Historical flat paths continue to identify the same rule and proof.
"""
from pathlib import Path, PurePosixPath
import re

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
    "kubatko_yeager_maggi_2013": "3d",
    "taylor_wingate_bos_2007": "2d",
    "graef_s2_2013": "2d",
    "zaidi_2026": "2d",
    "berntsen_espelid_1990": "2d",
    "cools_haegemans_1987": "2d",
    "cowper_1973": "2d",
    "day_taylor_2007": "2d",
    "dedoncker_robinson_1984": "2d",
    "hillion_1977": "2d",
    "laurie_1982": "2d",
    "laursen_gellert_1978": "2d",
    "lyness_jespersen_1975": "2d",
    "vioreanu_rokhlin_2014": "2d",
    "williams_shunn_jameson_2014": "2d",
    "graef_2013": "3d",
    "gimbutas_vioreanu_rokhlin_2013": "3d",
    "shunn_ham_2012": "3d",
    "zhang_cui_liu_2009": "2d", "dunavant_1985": "2d", "keast_1986": "3d",
    "stenger_1971_ball": "4d",
    "stroud_1967_ball": "4d",
    "sloane_hardin_cara_2003": "3d",
    "polytopes_s3_2010": "3d",
    "kuperberg_2006": "4d",
    "stroud_1964": "3d",
    "sawa_xu_2014": "4d",
    "grundmann_moller_1978": "4d",
    "slobodkins_tausch_2023": "2d",
    "albrecht_collatz_1958": "2d",
    "chuluunbaatar_2022": "2d",
    "diallo_worku_2026": "2d",
    "festa_sommariva_2012": "2d",
    "forbes_2024": "2d",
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
    "symmetric_equal_weights": "atlas/sym/equal_weights",
    "symmetric_embedded": "atlas/sym/embedded",
    "symmetric_interpolation": "atlas/sym/interpolation",
    "symmetric_pointcount_for_degree_n_PO": "atlas/sym/PO",
    "symmetric_pointcount_for_degree_n_NI": "atlas/sym/NI",
    "symmetric_pointcount_for_degree_n_NO": "atlas/sym/NO",
    "embedded": "atlas/asym/embedded",
    "interpolation": "atlas/asym/interpolation",
    "minimal_fully_symmetric": "atlas/sym/PI",
    "minimal_pointcount_for_degree_n_NI": "atlas/asym/NI",
    "minimal_pointcount_for_degree_n_NO": "atlas/asym/NO",
    "minimal_pointcount_for_degree_n_PI": "atlas/asym/PI",
    "minimal_pointcount_for_degree_n_PO": "atlas/asym/PO",
    "theoretical_weights": "atlas/asym/theoretical_weights",
    "symmetric_theoretical_weights": "atlas/sym/theoretical_weights",
}
ATLAS_IDS = {folder: family for family, folder in ATLAS_FOLDERS.items()}
ATLAS_IDS["atlas/boundary_collocated"] = "boundary_collocated"  # interim migration path


# Only these four family tags had a redundant quality suffix. The quality
# segment remains mandatory and disambiguates the shared MPC/SMPC tags.
NEGATIVE_TAGS = {
    f"{family}_pointcount_for_degree_n_{quality}": (quality, tag, tag + quality)
    for family, tag in (("minimal", "MPC"), ("symmetric", "SMPC"))
    for quality in ("NI", "NO")
}
_NEGATIVE_NAME = re.compile(r"^(CA-[A-Z0-9]+-\d+-\d+)-(NI|NO)-(S?MPC)(NI|NO)?(-[a-z])?(\.json|\.proof)?$")


def negative_name_variants(name, family=None):
    """Return canonical and historic spellings, only for matching NI/NO IDs."""
    match = _NEGATIVE_NAME.fullmatch(name)
    if not match:
        return (name,)
    prefix, quality, tag, old_quality, suffix, extension = match.groups()
    if old_quality and old_quality != quality:
        return (name,)
    if family is not None and NEGATIVE_TAGS.get(family) != (quality, tag, tag + quality):
        return (name,)
    suffix = (suffix or "") + (extension or "")
    canonical = f"{prefix}-{quality}-{tag}{suffix}"
    historic = f"{prefix}-{quality}-{tag}{quality}{suffix}"
    return (canonical, historic)


def resolve_negative_rule_path(path):
    """Use the exact historic/current tag counterpart for a missing replay input."""
    path = Path(path)
    if not path.is_file():
        for name in negative_name_variants(path.name):
            candidate = path.with_name(name)
            if candidate.is_file():
                return candidate
    return path


def compatible_family_tag(family, quality, tag, expected):
    spec = NEGATIVE_TAGS.get(family)
    return tag == expected or bool(spec and quality == spec[0] and tag in spec[1:] and expected in spec[1:])


def share_family_tag(tag, first, second):
    if tag == "MPC":
        allowed = {f"minimal_pointcount_for_degree_n_{q}" for q in ("PI", "PO", "NI", "NO")}
    elif tag == "SMPC":
        allowed = {f"symmetric_pointcount_for_degree_n_{q}" for q in ("NI", "NO")}
    else:
        return False
    return first in allowed and second in allowed and first != second


INTRINSIC_DIMENSION = {
    "interval": "1d", "line_gauss": "1d", "plane_gauss": "2d", "space_gauss": "3d", "hyperspace_gauss": "4d", "triangle": "2d", "square": "2d", "disk": "2d", "sphere": "2d", "torus": "2d", "cylinder": "3d", "cone": "3d",
    "tetra": "3d", "cube": "3d", "pyramid": "3d", "prism": "3d", "ball": "3d", "shell": "3d",
    "tesseract": "4d", "pentatope": "4d", "hyperball": "4d", "sphere3": "3d",
}
DIMENSIONS = ("1d", "2d", "3d", "4d")


# The domain identifier in rule JSON, proof hashes, and numerical programs
# stays sphere3; only physical directory names have changed.
DOMAIN_FOLDERS = {"sphere3": "hypersphere"}
DOMAIN_IDS = {folder: domain for domain, folder in DOMAIN_FOLDERS.items()}


def logical_domain(folder):
    return DOMAIN_IDS.get(folder, folder)


def physical_domain(domain):
    return DOMAIN_FOLDERS.get(domain, domain)


def domain_child(parent, domain):
    """Prefer the new spelling, accepting old isolated checkouts."""
    canonical = parent / physical_domain(domain)
    legacy = parent / domain
    return canonical if canonical.is_dir() or not legacy.is_dir() else legacy



def interval_root(rules):
    return Path(rules) / "literature" / "1d"


def literature_slug(family):
    return INTERVAL_FOLDERS.get(family, family)


# Logical family IDs are immutable, even when two papers use the same author/year
# or an umbrella family has multiple individual references.
ASYM_SLUG_IDS = {
    "jaskowiec_sukumar_2020": "jaskowiec_sukumar_2020_nonsym",
    "jaskowiec_sukumar_2021": "jaskowiec_sukumar_2021_nonsym",
    "papanicolopulos_2016": "papanicolopulos_asymmetric_2016",
}
POLYHEDRAL_SLUGS = {
    "mclaren_1963", "hardin_sloane_1992", "hardin_sloane_1996",
    "bellet_brachet_croisille_2022", "bellet_brachet_croisille_2024",
}
POLYHEDRAL_REFERENCES = {
    63: "mclaren_1963", 64: "hardin_sloane_1996", 65: "bellet_brachet_croisille_2022",
    66: "bellet_brachet_croisille_2024", 67: "hardin_sloane_1992",
}
NEW_LITERATURE_SLUG = re.compile(r"[a-z0-9_]+_[0-9]{4}")
EXPLICIT_SYMMETRIC = {
    "zaidi_2026",
    "berntsen_espelid_1990",
    "cowper_1973",
    "dedoncker_robinson_1984",
    "laurie_1982",
    "laursen_gellert_1978",
    "lyness_jespersen_1975",
    "vioreanu_rokhlin_2014",
    "williams_shunn_jameson_2014",
    "gimbutas_vioreanu_rokhlin_2013",
    "shunn_ham_2012",
    "zhang_cui_liu_2009", "dunavant_1985", "keast_1986",
    "jaskowiec_sukumar_2020", "jaskowiec_sukumar_2021", "papanicolopulos_2015",
    "papanicolopulos_2016", "polyhedra_symmetric", "chuluunbaatar_2022",
    "diallo_worku_2026", "frontin_2021", "wandzura_xiao_2003",
    "witherden_vincent_2015", "worku_hicken_zingg_2024", "williams_2020",
    "vandergalien_2026", "konyaev_1977", "gauss_legendre", "polytopes_s3_2010",
}
EXPLICIT_ASYMMETRIC = set(ASYM_SLUG_IDS.values()) | {"cools_haegemans_1987", "day_taylor_2007", "hillion_1977", "graef_2013", "polyhedra_nonsymmetric", "taylor_2008"}
REPO_RULES = Path(__file__).resolve().parents[1] / "rules"


def literature_family(dom, symmetry, slug):
    if dom == "interval":
        return INTERVAL_IDS.get(slug, slug if symmetry == "interpolation" else None)
    if dom == "sphere" and slug in POLYHEDRAL_SLUGS:
        return "polyhedra_symmetric" if symmetry == "sym" else "polyhedra_nonsymmetric"
    if symmetry == "asym" and slug in ASYM_SLUG_IDS:
        return ASYM_SLUG_IDS[slug]
    # Historical radial-literature IDs retain their meaning.
    return {"stroud_ball_1967": "stroud_1967_ball", "stenger_ball_1971": "stenger_1971_ball"}.get(slug, slug)


def literature_folders(rules, family=None, domain=None):
    """Enumerate canonical new leaf directories, never their metadata files."""
    # Atlas IDs cannot match the year-labelled literature slugs or their
    # multidimensional aliases. Only the two shared interval families also
    # have a literature leaf. Avoid walking unrelated directories each
    # time a search asks for its own family catalogue.
    if family in ATLAS_FOLDERS:
        if family not in INTERVAL_FOLDERS or domain not in (None, "interval"):
            return
        domain = "interval"
    root = Path(rules) / "literature"
    for dim in DIMENSIONS:
        dimension = root / dim
        if not dimension.is_dir():
            continue
        domains = [domain_child(dimension, domain)] if domain else sorted(dimension.iterdir())
        for ddir in domains:
            dom = logical_domain(ddir.name)
            if ddir != domain_child(dimension, dom) or not ddir.is_dir() or INTRINSIC_DIMENSION.get(dom) != dim:
                continue
            for sym in ("sym", "asym", "interpolation"):
                group = ddir / sym
                if not group.is_dir():
                    continue
                for path in sorted(group.iterdir()):
                    if not NEW_LITERATURE_SLUG.fullmatch(path.name):
                        continue
                    fid = literature_family(dom, sym, path.name)
                    # Resolve the requested logical family before touching
                    # the filesystem for unrelated literature leaves.
                    if fid is not None and (family is None or family == fid) and path.is_dir():
                        yield fid, dom, path


def new_layout(rules):
    return (Path(rules) / "literature" / "1d" / "interval").is_dir()


def new_literature_directory(rules, family, domain, symmetry=None, reference=None, interpolation=False):
    """Destination for a new literature rule, using source's declared family
    class, then the atlas symmetry convention for mixed literature."""
    if interpolation:
        sym = "interpolation"
    elif family in EXPLICIT_SYMMETRIC or domain in ("interval", "line_gauss"):
        sym = "sym"
    elif family in EXPLICIT_ASYMMETRIC:
        sym = "asym"
    else:
        key = symmetry or "none"
        disk = domain in ("disk", "plane_gauss") and re.fullmatch(r"d[0-9]+", key) and int(key[1:]) % 2 == 0
        sym = "sym" if key == "full" or disk else "asym"
    slug = next((name for name, fid in ASYM_SLUG_IDS.items() if fid == family), literature_slug(family))
    if family.startswith("polyhedra_"):
        slug = POLYHEDRAL_REFERENCES.get(reference)
        if slug is None:
            raise ValueError(f"{family}: a publication reference is required")
    slug = {"stroud_1967_ball": "stroud_ball_1967", "stenger_1971_ball": "stenger_ball_1971"}.get(slug, slug)
    return Path(rules) / "literature" / INTRINSIC_DIMENSION[domain] / physical_domain(domain) / sym / slug


def rule_destination(rules, rule):
    """Choose exact existing rule location, or classify a newly imported rule."""
    rules = Path(rules)
    family, dom = rule["family"], rule["domain"]
    name = rule["id"] + ".json"
    for d, folder in domain_directories(rules, family):
        if d == dom and (folder / name).is_file():
            return folder
    if new_layout(rules) and (dom == "interval" or family not in ATLAS_FOLDERS):
        # Respect the predeclared interpolation-family folder. Existing ordinary
        # literature families keep their source buckets.
        declared = [folder for d, folder in domain_directories(rules, family) if d == dom and folder.parent.name == "interpolation"]
        if declared:
            return declared[0]
        symmetry = rule.get("symmetry")
        if not symmetry and family not in EXPLICIT_SYMMETRIC | EXPLICIT_ASYMMETRIC and dom != "interval":
            from atlas_symmetry import rule_symmetry_key
            from rule_io import unpack_rule
            symmetry = rule_symmetry_key(unpack_rule(dict(rule)))
        return new_literature_directory(rules, family, dom, symmetry, rule.get("reference"))
    return domain_directory(rules, family, dom)


def family_directory(rules, family, *, literature_leaves=None):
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
    if literature_leaves is None:
        literature_leaves = [(dom, path) for _, dom, path in literature_folders(rules, family)]
    homes = [path for _, path in literature_leaves if (path / "family.json").is_file()]
    if len(homes) > 1:
        raise ValueError(f"duplicate metadata directory for {family}")
    if homes:
        return homes[0]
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


def domain_directory(rules, family, domain, *, family_home=None, leaves=None):
    rules = Path(rules)
    old = domain_child(rules / family, domain)
    dim = INTRINSIC_DIMENSION.get(domain)
    folder = family_directory(rules, family) if family_home is None else family_home
    if leaves is None:
        leaves = [path for _, _, path in literature_folders(rules, family, domain)]
    if leaves:
        # Metadata home if it covers this domain, otherwise stable first leaf.
        # Readers of a mixed family must use domain_directories or rule_file.
        return folder if folder in leaves else leaves[0]
    if new_layout(rules) and dim and (domain == "interval" and family in INTERVAL_FOLDERS
                                    or family in LITERATURE_HOMES and family not in ATLAS_FOLDERS):
        if family.startswith("polyhedra_"):
            return folder
        return new_literature_directory(rules, family, domain)
    if dim:
        # Atlas multidimensional destinations belong only to their selected
        # metadata directory, even when an old flat family still exists.
        if family in ATLAS_FOLDERS and domain != "interval":
            return domain_child(folder, domain)
        nested = domain_child(rules / "literature" / dim / literature_slug(family), domain)
        if nested.is_dir():
            return nested
        # Older checkouts and isolated fixtures may have the original layout.
        if folder == rules / family and folder.is_dir() and (domain != "interval" or old.is_dir()):
            return old
        if ((domain == "interval" and family in INTERVAL_FOLDERS)
                or (dim != "1d" and (family in LITERATURE_HOMES or folder.parent.name in DIMENSIONS))):
            return nested
    return domain_child(folder, domain)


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
    seen = set()
    for family, _, path in literature_folders(rules):
        if not (path / "family.json").is_file():
            continue
        if family in seen:
            raise ValueError(f"duplicate metadata directory for {family}")
        seen.add(family)
        dirs[family] = path
    return sorted(dirs.items())


def domain_directories(rules, family, *, literature_leaves=None):
    rules = Path(rules)
    leaves = ([(dom, path) for _, dom, path in literature_folders(rules, family)]
              if literature_leaves is None else literature_leaves)
    folder = family_directory(rules, family, literature_leaves=leaves)
    dirs = {logical_domain(p.name): p for p in folder.iterdir() if p.is_dir() and p.name != "__pycache__" and p == domain_child(folder, logical_domain(p.name))} if folder.is_dir() else {}
    # A family may span multiple symmetry buckets in one domain. Each leaf
    # is scanned exactly once; a stale pre-migration directory cannot shadow it.
    if leaves:
        seen_domains = {dom for dom, _ in leaves}
        dirs = {dom: path for dom, path in dirs.items() if dom not in seen_domains}
    else:
        seen_domains = set()
    slug = literature_slug(family)
    for dim in DIMENSIONS:
        root = rules / "literature" / dim / slug
        if not root.is_dir():
            continue
        for path in root.iterdir():
            if not path.is_dir() or path.name == "__pycache__":
                continue
            dom = logical_domain(path.name)
            if path != domain_child(root, dom):
                continue
            if INTRINSIC_DIMENSION.get(dom) != dim:
                raise ValueError(f"wrong intrinsic dimension: {path}")
            if dom in seen_domains:
                continue
            if dom in dirs and dirs[dom] != path:
                raise ValueError(f"duplicate domain directories for {family}/{dom}")
            dirs[dom] = path
    return sorted([*dirs.items(), *leaves], key=lambda item: (item[0], str(item[1])))


def domain_rule_files(rules, domain, pattern="CA-*.json"):
    """Read both current and legacy layouts, including isolated fixtures."""
    rules = Path(rules)
    paths = []
    for name in {domain, physical_domain(domain)}:
        paths.extend(rules.glob(f"*/{name}/{pattern}"))
        paths.extend(rules.glob(f"literature/*d/*/{name}/{pattern}"))
        paths.extend(rules.glob(f"literature/*d/{name}/*/*/{pattern}"))
        paths.extend(rules.glob(f"atlas/*/{name}/{pattern}"))
        paths.extend(rules.glob(f"atlas/*/*/{name}/{pattern}"))
    # Do not let stale local rule files become canonical warm starts or
    # point-count bounds. Historical flat layouts remain readable when they
    # really are the selected layout.
    selected = []
    directories = {}
    # Hold a snapshot only for this lookup: new rules on the next search
    # iteration must remain visible, including newly created family leaves.
    all_leaves = None
    for path in set(paths):
        try:
            family, actual_domain, _ = path_identity("rules/" + path.relative_to(rules).as_posix())
        except ValueError:
            continue
        if actual_domain != domain:
            continue
        if family not in directories:
            if all_leaves is None:
                all_leaves = {}
                for fid, dom, leaf in literature_folders(rules):
                    all_leaves.setdefault(fid, []).append((dom, leaf))
            directories[family] = {folder for dom, folder in domain_directories(
                rules, family, literature_leaves=all_leaves.get(family, [])) if dom == domain}
        if path.parent in directories[family]:
            selected.append(path)
    return sorted(selected)


def rule_files(rules, suffix=".json"):
    # A bulk walk needs the literature layout only once, not once per
    # family. Keep the snapshot local to this generator.
    leaves = {}
    for family, dom, path in literature_folders(rules):
        leaves.setdefault(family, []).append((dom, path))
    for family, _ in family_directories(rules):
        yield from family_rule_files(rules, family, suffix,
                                     literature_leaves=leaves.get(family, []))


def family_rule_files(rules, family, suffix=".json", *, literature_leaves=None):
    for _, directory in domain_directories(rules, family, literature_leaves=literature_leaves):
        yield from (p for p in sorted(directory.glob("*" + suffix)) if p.name != "family.json")


def path_identity(path):
    """Return logical (family, domain, name), validating nested dimension."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    if len(parts) == 4 and parts[0] == "rules" and parts[1] not in ("atlas", "literature"):
        return parts[1], logical_domain(parts[2]), parts[3]
    if len(parts) in (5, 6) and parts[:2] == ("rules", "atlas"):
        folder = "/".join(parts[1:-2])
        if folder in ATLAS_IDS and logical_domain(parts[-2]) in INTRINSIC_DIMENSION:
            return ATLAS_IDS[folder], logical_domain(parts[-2]), parts[-1]
    if len(parts) == 7 and parts[:2] == ("rules", "literature"):
        dim, domain, sym, slug, name = parts[2:]
        domain = logical_domain(domain)
        if (INTRINSIC_DIMENSION.get(domain) == dim and sym in ("sym", "asym", "interpolation")
                and NEW_LITERATURE_SLUG.fullmatch(slug)):
            family = literature_family(domain, sym, slug)
            if family is not None:
                return family, domain, name
    if len(parts) == 6 and parts[:2] == ("rules", "literature"):
        dim, slug, domain, name = parts[2:]
        domain = logical_domain(domain)
        family = INTERVAL_IDS.get(slug, slug)
        if (INTRINSIC_DIMENSION.get(domain) == dim
                and ((dim == "1d" and slug in INTERVAL_IDS)
                     or (dim != "1d" and literature_slug(family) == slug))):
            return family, domain, name
    raise ValueError(f"not a canonical rule path: {path}")


def rule_file(rules, family, domain, name):
    """Resolve a known rule in a mixed family without guessing its symmetry."""
    choices = [path / name for _, _, path in literature_folders(rules, family, domain)
               if (path / name).is_file()]
    if len(choices) > 1:
        raise ValueError(f"duplicate rule {family}/{domain}/{name}")
    if choices:
        return choices[0]
    folder = domain_directory(rules, family, domain)
    for alternate in negative_name_variants(name, family):
        if (folder / alternate).is_file():
            return folder / alternate
    return folder / name


def old_nested_rule_path(path):
    family, domain, name = path_identity(path)
    dim = INTRINSIC_DIMENSION.get(domain)
    if dim and ((dim == "1d" and family in INTERVAL_FOLDERS)
                or (dim != "1d" and family in LITERATURE_HOMES)):
        return str(PurePosixPath("rules", "literature", dim, literature_slug(family), domain, name))
    return str(PurePosixPath(path))


def relocated_rule_path(path, *, family_home=None, leaves=None):
    family, domain, name = path_identity(path)
    if new_layout(REPO_RULES):
        if leaves is None:
            leaves = [folder for _, _, folder in literature_folders(REPO_RULES, family, domain)]
        for folder in leaves:
            if (folder / name).is_file():
                return "rules/" + (folder / name).relative_to(REPO_RULES).as_posix()
        if domain == "interval" and family in INTERVAL_FOLDERS or family in LITERATURE_HOMES and family not in ATLAS_FOLDERS:
            if not family.startswith("polyhedra_"):
                folder = domain_directory(REPO_RULES, family, domain, family_home=family_home, leaves=leaves)
                return "rules/" + (folder / name).relative_to(REPO_RULES).as_posix()
    if family in ATLAS_FOLDERS:
        return "rules/" + (domain_child(REPO_RULES / ATLAS_FOLDERS[family], domain) / name).relative_to(REPO_RULES).as_posix()
    return old_nested_rule_path(path)


def legacy_redirect_folders():
    """Compute historical aliases from one directory snapshot per site build.

    No persistent cache: later search/import operations see new directories.
    """
    leaves = {}
    for family, domain, folder in literature_folders(REPO_RULES):
        leaves.setdefault((family, domain), []).append(folder)
    for family in set(INTERVAL_FOLDERS) | set(LITERATURE_HOMES) | set(ATLAS_FOLDERS):
        home = family_directory(REPO_RULES, family)
        for domain in INTRINSIC_DIMENSION:
            old = f"rules/{family}/{domain}/CA-legacy.json"
            moved = relocated_rule_path(old, family_home=home, leaves=leaves.get((family, domain), []))
            if moved != old:
                yield family, domain, moved.removeprefix("rules/").rsplit("/", 1)[0]


def equivalent_rule_paths(path):
    """All historic and current paths of the same logical rule."""
    family, domain, name = path_identity(path)
    candidates = [str(PurePosixPath(path)), relocated_rule_path(path), old_nested_rule_path(path), legacy_rule_path(path)]
    for _, _, folder in literature_folders(REPO_RULES, family, domain):
        candidates.append("rules/" + (folder / name).relative_to(REPO_RULES).as_posix())
    if domain in DOMAIN_FOLDERS:
        # Exact-copy/proof references may point to a revision before the
        # physical rename, even when the working tree is already relocated.
        for candidate in list(candidates):
            parts = list(PurePosixPath(candidate).parts)
            if len(parts) == 7 and parts[1] == "literature":
                index = 3
            else:
                index = len(parts)-2
            for spelling in (domain, physical_domain(domain)):
                parts[index] = spelling
                candidates.append(str(PurePosixPath(*parts)))
    for candidate in list(candidates):
        p = PurePosixPath(candidate)
        candidates.extend(str(p.with_name(n)) for n in negative_name_variants(p.name, family))
    return list(dict.fromkeys(candidates))


def legacy_rule_path(path):
    family, domain, name = path_identity(path)
    return str(PurePosixPath("rules", family, domain, name))
