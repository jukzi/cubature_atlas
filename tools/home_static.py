"""Build the initial, indexable homepage from the same Atlas rule payload.

The browser still rebuilds the interactive matrix when JavaScript starts or
the quality filters change. This initial HTML represents the default filter:
symmetric geometry and positive weights, minimum known count through degree
19, using the same viewable rules and analytic Gauss-product candidates.
"""
import html
import re
from urllib.parse import urlencode

from domain_order import GROUPS
FORMULA = ("gauss", "lob", "cc", "nc")
MAX_DEGREE = 19
GEOMETRY = 2
WEIGHTS = "positive"
WEIGHT_NAMES = (None, "positive", "equal", "theoretical")


def esc(value):
    return html.escape(str(value), quote=True)


def rule_spec(rule):
    if rule.get("filter") is not None:
        return rule["filter"]
    q = rule.get("q", "")
    return {
        "geometry": (5 if rule.get("bc") else 2 if (rule.get("sym") or [""])[0] == "full" else 1)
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


def matches(spec, geometry=GEOMETRY, weights=WEIGHTS):
    if geometry == 3:
        return spec.get("geometry",0) >= 1 and bool(spec.get("embedded")) and (weights is None or weights in spec.get("embeddedWeights", []))
    return spec.get("geometry", 0) >= geometry and (weights is None or weights in spec.get("weights", []))


def family_matches(family, domain, rules, geometry=GEOMETRY, weights=WEIGHTS):
    guarantee = family.get("role") == "literature" and family.get("filter") is None
    return bool(rules) and (guarantee or matches(family_spec(family, domain), geometry, weights)) and all(
        matches(rule_spec(r), geometry, weights) for r in rules)


def domain_limit(data, domain):
    return min([5] + [(family.get("filter") or {}).get("geometryLimitByDomain", {}).get(domain, 5)
                      for family in data.get("families", [])])


def geometry_limits(data):
    limits = {}
    for _, domains in GROUPS:
        for domain in domains:
            lim = domain_limit(data, domain)
            if lim < 5:
                limits[domain] = lim
    return limits


def family_source(family, domain, rules, geometry=GEOMETRY, weights=WEIGHTS):
    role = family.get("role")
    if role == "pi":
        return "found"
    if role == "po":
        return "out"
    if geometry == 3 and family.get("formula"):
        return "f:" + family["id"]
    if family.get("formula"):
        return family["formula"]
    if role == "literature":
        # The browser only offers named literature-family selectors on
        # the interval, and only if every stored member satisfies the filter.
        if set(family.get("rules", {})) <= {"interval"} and (geometry == 3 or family_matches(family, domain, rules, geometry, weights)):
            return "f:" + family["id"]
        return "lit"
    return "f:" + family["id"]


def family_short_label(family, lang):
    short = family.get("short") or {}
    name = family.get("name") or {}
    return short.get(lang) or short.get("en") or name.get(lang) or name.get("en") or family.get("id", "")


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
    if domain in ("tesseract", "pentatope", "hyperspace_gauss"):
        return m**4
    if domain == "line_gauss":
        return m
    if domain == "plane_gauss":
        return m * m
    if domain == "space_gauss":
        return m**3
    raise ValueError(domain)


def formula_candidates(data, domain, n, geometry=GEOMETRY, weights=WEIGHTS):
    # Only stored interval formula families are represented on Home.
    # Multidimensional Gauss products are intentionally not candidates.
    if domain != "interval" or geometry == 3:
        return
    stored = data.get("stored", {})
    filters = dict(data.get("formulaFilters", {}))
    for f in data.get("families", []):
        if f.get("formula"):
            filters[f["formula"]] = family_spec(f, None)
    for k in FORMULA:
        spec = filters.get(k)
        if spec is not None:
            if not matches(spec, geometry, weights):
                continue
        deg = formula_degree(k, n)
        if deg not in stored.get(k, {}).get("interval" if k == "gauss" else domain, []):
            continue
        count = (gauss_count(domain, deg) if k == "gauss" else
                 max(2, (deg+4)//2) if k == "lob" else
                 (2 if deg < 2 else deg + (deg % 2 == 0)))
        yield {"id": None, "deg": deg, "n": count, "src": k}


def _rank_rule(r):
    # Prefer the nearest degree, then an exact stored ID on ties.
    return (r["n"], r["deg"], r["id"] is None, r["id"] or "")


def best_table(data, geometry=GEOMETRY, weights=WEIGHTS):
    """One pass over eligible rule metadata; then fill the nineteen rows."""
    best = {}
    for _, domains in GROUPS:
        for domain in domains:
            if domain_limit(data, domain) < geometry:
                continue
            candidates = []
            for family in data.get("families", []):
                if (family.get("embeddedOnly") and geometry != 3) or (domain != "interval" and family.get("formula") == "gauss"):
                    continue
                rules = family.get("rules", {}).get(domain, [])
                if geometry == 3 or family.get("role") == "literature":
                    selected = [r for r in rules if matches(rule_spec(r), geometry, weights)]
                else:
                    selected = rules if family_matches(family, domain, rules, geometry, weights) else []
                if not selected:
                    continue
                src = family_source(family, domain, rules, geometry, weights)
                label = family_short_label(family, data.get("lang", "en"))
                candidates.extend(dict(id=r["id"], n=r["n"], deg=r["deg"], src=src, label=label, lower=(r.get("embedding") or {}).get("points"),
                                       evaluations=(r.get("embedding") or {}).get("evaluations",r["n"]),
                                       shared=(r.get("embedding") or {}).get("shared"), extra=(r.get("embedding") or {}).get("extra",0))
                                  for r in selected if r.get("id") and r.get("n", 0) > 0)

            for n in range(1, MAX_DEGREE+1):
                eligible = [r for r in candidates if (r["deg"] == n if geometry == 3 else r["deg"] >= n)]
                eligible.extend(formula_candidates(data, domain, n, geometry, weights))
                if eligible:
                    best[domain, n] = min(eligible, key=(lambda r: (r["evaluations"], r.get("lower") or r["n"], *_rank_rule(r)[1:])) if geometry == 3 else _rank_rule)
    return best


def home_matrix_payload(data, lang):
    """Compact stored-rule lookup for the homepage matrix across all quality filters.

    Formula candidates (Gauss, Lobatto, Clenshaw-Curtis, Newton-Cotes) remain
    computed synchronously by the browser from the small `stored` and
    `formulaFilters` maps, so only winning stored rules need to be indexed here.
    """
    limits = geometry_limits(data)
    rule_index = {}
    home_rules = []
    home_matrix = {}
    families = data.get("families", [])
    for g in range(6):
        for w_idx, w_name in enumerate(WEIGHT_NAMES):
            combo = {}
            for _, domains in GROUPS:
                for domain in domains:
                    if g > limits.get(domain, 5):
                        continue
                    candidates = []
                    for family in families:
                        if (family.get("embeddedOnly") and g != 3) or (domain != "interval" and family.get("formula") == "gauss"):
                            continue
                        rules = family.get("rules", {}).get(domain, [])
                        if g == 3 or family.get("role") == "literature":
                            selected = [r for r in rules if matches(rule_spec(r), g, w_name)]
                        else:
                            selected = rules if family_matches(family, domain, rules, g, w_name) else []
                        if not selected:
                            continue
                        src = family_source(family, domain, rules, g, w_name)
                        label = family_short_label(family, lang)
                        candidates.extend(
                            {"id": r["id"], "n": r["n"], "deg": r["deg"], "src": src, "label": label, "lower": (r.get("embedding") or {}).get("points"),
                             "evaluations":(r.get("embedding") or {}).get("evaluations",r["n"]),
                             "shared":(r.get("embedding") or {}).get("shared"), "extra":(r.get("embedding") or {}).get("extra",0)}
                            for r in selected if r.get("id") and r.get("n", 0) > 0
                        )
                    if not candidates:
                        continue
                    row = []
                    has_any = False
                    for n in range(1, MAX_DEGREE + 1):
                        eligible = [r for r in candidates if (r["deg"] == n if g == 3 else r["deg"] >= n)]
                        if not eligible:
                            row.append(-1)
                            continue
                        best = min(eligible, key=(lambda r: (r["evaluations"], r.get("lower") or r["n"], *_rank_rule(r)[1:])) if g == 3 else _rank_rule)
                        key = (best["n"], best["deg"], best["src"], best["id"], best["label"])
                        if g == 3:
                            key += (best["lower"],best["evaluations"],best["shared"] if best["shared"] is not None else best["lower"],best["extra"])
                        idx = rule_index.get(key)
                        if idx is None:
                            idx = len(home_rules)
                            rule_index[key] = idx
                            home_rules.append(list(key))
                        row.append(idx)
                        has_any = True
                    if has_any:
                        combo[domain] = row
            if combo:
                home_matrix["%d,%d" % (g, w_idx)] = combo
    return {
        "geometryLimits": limits,
        "homeRules": home_rules,
        "homeMatrix": home_matrix,
    }


def domain_href(domain):
    return "./?" + urlencode(dict(tab="stats", dom=domain, geometry=str(GEOMETRY),
                                  weights="1", qualityVersion="3"))


def home_href(domain, rule):
    query = dict(tab="rule", dom=domain, n=str(rule["deg"]), src=rule["src"],
                 geometry=str(GEOMETRY), weights="1", qualityVersion="3")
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
    # The shared fixed-layout columns cover the degree and every domain.
    # The browser preserves this group when a filter replaces the rows.
    chunks = ['<colgroup><col span="%d"></colgroup>' % (len(columns)+1),
              "<thead>", *top, "</tr>", *names, "</tr></thead><tbody>"]
    for degree in range(1, MAX_DEGREE+1):
        chunks.append('<tr><th scope="row">%d</th>' % degree)
        for domain, label, last in columns:
            rule = matrix.get((domain, degree))
            sep = " home-group-end" if last else ""
            if rule is None:
                chunks.append('<td class="home-missing%s" aria-label="%s">–</td>' %
                              (sep, esc(t.get("homeMissing", "No matching rule"))))
                continue
            formula_labels = {"gauss": "srcGaussL" if domain == "interval" else "srcGaussB",
                              "lob": "srcLobB", "cc": "srcCcB", "nc": "srcNcB"}
            family = rule.get("label") or t.get(formula_labels.get(rule["src"], ""), rule["src"])
            title = "%s · %s %d · %d %s · %s" % (
                label, t["rpDegree"], rule["deg"], rule["n"], t["nodes"], family)
            rid = ' data-rule="%s"' % esc(rule["id"]) if rule["id"] else ""
            chunks.append('<td%s><a href="%s" data-domain="%s" data-degree="%d"%s title="%s" aria-label="%s">%d</a></td>' %
                          (' class="home-group-end"' if last else "", esc(home_href(domain, rule)),
                           domain, rule["deg"], rid, esc(title), esc(title), rule["n"]))
        chunks.append("</tr>")
    chunks.append("</tbody>")
    return "".join(chunks)


EMPTY_TRANSLATION = re.compile(r'(<(?P<tag>[a-zA-Z0-9:-]+)\b[^>]*\bdata-i="(?P<key>[^"]+)"[^>]*>)(</(?P=tag)>)')


def initial_header(template, t):
    """Render the localized workspace menu before the shared app script loads."""
    def render_nav(match):
        nav = EMPTY_TRANSLATION.sub(
            lambda m: m[1]+esc(t.get(m["key"], ""))+m[4], match.group())
        nav = nav.replace('data-i-label="workspaceLabel"',
                          'data-i-label="workspaceLabel" aria-label="'+esc(t["workspaceLabel"])+'"', 1)
        # The static homepage is the visible panel. showWorkspace restores the
        # actual URL-selected tab and its keyboard state when JS initializes.
        def select_tab(button):
            selected = button["workspace"] == "home"
            return button[0][:-1] + (' aria-selected="%s" tabindex="%s">' %
                                     ("true" if selected else "false", "0" if selected else "-1"))
        return re.sub(r'<button\b[^>]*data-workspace-tab="(?P<workspace>[^"]+)"[^>]*>', select_tab, nav)

    template = re.sub(r'<nav\b[^>]*id="workspaces"[^>]*>.*?</nav>', render_nav, template, count=1, flags=re.S)
    # These bars have no controls until the app initializes; don't flash the
    # empty domain strip and filter punctuation above the static homepage.
    for bar in ("tabbar", "quality-filters"):
        template = re.sub(r'(<div\b[^>]*id="'+bar+r'"[^>]*)(>)', r'\1 hidden\2', template, count=1)
    return template


def initial_html(template, data, t):
    # Fill text directly at build time, before the script payload is inserted.
    # JS applyLang still replaces it when a view is initialized.
    template = initial_header(template, t)
    # Keep the global footer's bibliography link visible to crawlers and
    # readers before JavaScript, in every generated language.
    template = re.sub(r"<footer>.*?</footer>",
                      lambda footer: EMPTY_TRANSLATION.sub(
                          lambda m: m[1]+esc(t.get(m["key"], ""))+m[4], footer.group()),
                      template, count=1, flags=re.S)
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
