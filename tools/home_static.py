"""Build the initial, indexable homepage from the same Atlas rule payload.

The browser still rebuilds the interactive matrix when JavaScript starts or
the quality filters change. This initial HTML represents the default filter:
symmetric geometry and positive weights, minimum known count through degree
19, using the same viewable rules and analytic Gauss-product candidates.
"""
import html
import re
from urllib.parse import urlencode

GROUPS = (
    ("1D", ("interval",)),
    ("2D", ("triangle", "square", "disk", "sphere", "torus")),
    ("3D", ("tetra", "cube", "pyramid", "prism", "ball", "shell", "cylinder", "cone", "sphere3")),
    ("4D", ("tesseract", "pentatope", "hyperball")),
)
FORMULA = ("gauss", "lob", "cc", "nc")
MAX_DEGREE = 19
GEOMETRY = 2
WEIGHTS = "positive"


def esc(value):
    return html.escape(str(value), quote=True)


def rule_spec(rule):
    if rule.get("filter") is not None:
        return rule["filter"]
    q = rule.get("q", "")
    return {
        "geometry": (4 if rule.get("bc") else 2 if (rule.get("sym") or [""])[0] == "full" else 1)
        if q.endswith("I") else 0,
        "weights": ["positive"] if q.startswith("P") else [],
    }


def family_spec(family, domain):
    q = family.get("quality") or ""
    spec = family.get("filter") or {
        "geometry": int(q.endswith("I")), "weights": ["positive"] if q.startswith("P") else [],
    }
    return dict(spec, geometry=spec.get("geometryByDomain", {}).get(domain, spec.get("geometry", 0)),
                weights=spec.get("weightsByDomain", {}).get(domain, spec.get("weights", [])))


def matches(spec):
    return spec.get("geometry", 0) >= GEOMETRY and WEIGHTS in spec.get("weights", [])


def family_matches(family, domain, rules):
    guarantee = family.get("role") == "literature" and family.get("filter") is None
    return bool(rules) and (guarantee or matches(family_spec(family, domain))) and all(
        matches(rule_spec(r)) for r in rules)


def domain_limit(data, domain):
    return min([4] + [(family.get("filter") or {}).get("geometryLimitByDomain", {}).get(domain, 4)
                      for family in data.get("families", [])])


def family_source(family, domain, rules):
    role = family.get("role")
    if role == "pi":
        return "found"
    if role == "po":
        return "out"
    if family.get("formula"):
        return family["formula"]
    if role == "literature":
        # The browser only offers named literature-family selectors on
        # the interval, and only if every stored member satisfies the filter.
        if set(family.get("rules", {})) <= {"interval"} and family_matches(family, domain, rules):
            return "f:" + family["id"]
        return "lit"
    return "f:" + family["id"]


def formula_degree(kind, n):
    if kind == "gauss":
        return 2 * ((n + 2) // 2) - 1
    if kind == "lob":
        return 2 * max(2, (n + 4) // 2) - 3
    count = 2 if n < 2 else n + (n % 2 == 0)
    return 1 if count == 2 else count


def gauss_count(domain, degree):
    m = (degree + 2) // 2
    if domain == "interval":
        return m
    if domain in ("triangle", "square"):
        return m * m
    if domain in ("tetra", "cube", "pyramid", "prism"):
        return m**3
    if domain == "sphere":
        return 2 * m * m
    if domain == "disk":
        return (degree + 1) * ((degree + 5) // 4)
    if domain == "ball":
        return 2 * m**3
    if domain == "shell":
        return (m + 1) * 2 * m * m
    if domain == "torus":
        return 2 * m * (2 * m + 2)
    if domain in ("cylinder", "cone"):
        return ((2*m + 4) // 4) * 2 * m * m
    if domain == "sphere3":
        return ((m + 1) // 2) * (2*m)**2
    if domain == "hyperball":
        return ((m + 1) // 2)**2 * (2*m)**2
    if domain in ("tesseract", "pentatope"):
        return m**4
    raise ValueError(domain)


def formula_candidates(data, domain, n):
    stored = data.get("stored", {})
    filters = dict(data.get("formulaFilters", {}))
    for f in data.get("families", []):
        if f.get("formula"):
            filters[f["formula"]] = family_spec(f, None)
    for k in FORMULA if domain == "interval" else ("gauss",):
        spec = filters.get(k)
        if spec is not None:
            if domain != "interval" and spec.get("productGeometry"):
                g = spec["productGeometry"]
                spec = dict(spec, geometry=g.get(domain, g.get("default", 0)))
            if not matches(spec):
                continue
        deg = formula_degree(k, n)
        if deg not in stored.get(k, {}).get("interval" if k == "gauss" else domain, []):
            continue
        if k == "gauss" and domain == "disk":
            deg = n
        count = (gauss_count(domain, deg) if k == "gauss" else
                 max(2, (deg+4)//2) if k == "lob" else
                 (2 if deg < 2 else deg + (deg % 2 == 0)))
        yield {"id": None, "deg": deg, "n": count, "src": k}


def best_table(data):
    """One pass over eligible rule metadata; then fill the nineteen rows."""
    best = {}
    for _, domains in GROUPS:
        for domain in domains:
            if domain_limit(data, domain) < GEOMETRY:
                continue
            candidates = []
            for family in data.get("families", []):
                rules = family.get("rules", {}).get(domain, [])
                if family.get("role") == "literature":
                    selected = [r for r in rules if matches(rule_spec(r))]
                else:
                    selected = rules if family_matches(family, domain, rules) else []
                if not selected:
                    continue
                src = family_source(family, domain, rules)
                candidates.extend(dict(id=r["id"], n=r["n"], deg=r["deg"], src=src)
                                  for r in selected if r.get("id") and r.get("n", 0) > 0)

            def rank(r):
                # Prefer the nearest degree, then an exact stored ID on ties.
                return (r["n"], r["deg"], r["id"] is None, r["id"] or "")

            for n in range(1, MAX_DEGREE+1):
                eligible = [r for r in candidates if r["deg"] >= n]
                eligible.extend(formula_candidates(data, domain, n))
                if eligible:
                    best[domain, n] = min(eligible, key=rank)
    return best


def domain_href(domain):
    return "./?" + urlencode(dict(tab="stats", dom=domain, geometry=str(GEOMETRY),
                                  weights="1", qualityVersion="2"))


def home_href(domain, rule):
    query = dict(tab="rule", dom=domain, n=str(rule["deg"]), src=rule["src"],
                 geometry=str(GEOMETRY), weights="1", qualityVersion="2")
    if rule["id"]:
        query["rule"] = rule["id"]
    return "./?" + urlencode(query)


def render_matrix(data, t):
    matrix = best_table(data)
    top = ['<tr><th class="home-degree" scope="col" rowspan="2">' + esc(t["degree"]) + '</th>']
    names = ["<tr>"]
    columns = []
    for group, domains in GROUPS:
        top.append('<th class="home-domain-group home-group-end" scope="colgroup" colspan="%d">%s</th>' %
                   (len(domains), esc(group)))
        for i, domain in enumerate(domains):
            last = i == len(domains)-1
            label = t.get("dom_"+domain, domain)
            names.append('<th scope="col" data-dom="%s"%s><a class="home-domain-name" href="%s" aria-label="%s">%s</a></th>' %
                         (domain, ' class="home-group-end"' if last else "", esc(domain_href(domain)),
                          esc(label+" · "+t.get("domGoStats", "Overview")), esc(label)))
            columns.append((domain, label, last))
    chunks = ["<thead>", *top, "</tr>", *names, "</tr></thead><tbody>"]
    for degree in range(1, MAX_DEGREE+1):
        chunks.append('<tr><th scope="row">%d</th>' % degree)
        for domain, label, last in columns:
            rule = matrix.get((domain, degree))
            sep = " home-group-end" if last else ""
            if rule is None:
                chunks.append('<td class="home-missing%s" aria-label="%s">–</td>' %
                              (sep, esc(t.get("homeMissing", "No matching rule"))))
                continue
            title = "%s · %s %d · %d %s · %s: %s" % (
                label, t["rpDegree"], rule["deg"], rule["n"], t["nodes"],
                t["qualityWeights"], t["qualityPositive"])
            rid = ' data-rule="%s"' % esc(rule["id"]) if rule["id"] else ""
            chunks.append('<td%s><a href="%s" data-domain="%s" data-degree="%d"%s title="%s" aria-label="%s">%d</a></td>' %
                          (' class="home-group-end"' if last else "", esc(home_href(domain, rule)),
                           domain, rule["deg"], rid, esc(title), esc(title), rule["n"]))
        chunks.append("</tr>")
    chunks.append("</tbody>")
    return "".join(chunks)


EMPTY_TRANSLATION = re.compile(r'(<(?P<tag>[a-zA-Z0-9:-]+)\b[^>]*\bdata-i="(?P<key>[^"]+)"[^>]*>)(</(?P=tag)>)')


def initial_html(template, data, t):
    # Fill text directly at build time, before the script payload is inserted.
    # JS applyLang still replaces it when a view is initialized.
    match = re.search(r'<section id="atlas-home"[^>]*>.*?</section>(?=\s*<section id="gebiete")', template, re.S)
    if not match:
        return template
    home = match.group()
    home = home.replace('data-workspace="home" hidden>', 'data-workspace="home">', 1)
    home = EMPTY_TRANSLATION.sub(
        lambda m: m[1]+esc(t.get(m["key"], ""))+m[4], home)
    home = home.replace("<thead></thead><tbody></tbody>", render_matrix(data, t), 1)
    note = ('<noscript><style>#workspaces,#tabbar,#data-domains,#quality-filters,#b-theme{display:none!important}</style>'
            '<p class="home-endnote">%s <a href="rules/index.html">%s</a>.</p></noscript>' %
            (esc(t["homeNoScript"]), esc(t["rpIndex"])))
    guide = home.find('<section class="quality-guide"')
    if guide >= 0:
        home = home[:guide] + note + home[guide:]
    else:
        home = home[:-len("</section>")] + note + "</section>"
    return template[:match.start()] + home + template[match.end():]
