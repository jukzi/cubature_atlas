"""Pre-render the Explanations workspace from the same localized build data."""
import html
import re

from home_static import EMPTY_TRANSLATION
from domain_order import GROUPS

STALE = {
    "de": "Hinweis: Diese Übersetzung ist eventuell nicht aktuell; maßgeblich ist die englische Fassung.",
    "ru": "Примечание: этот перевод может быть устаревшим; определяющей является английская версия.",
    "zh": "注意：此译文可能已过时，请以英文版为准。",
}


def esc(value):
    return html.escape(str(value), quote=True)


def localized(family, key, lang):
    values = family.get(key, {})
    return values.get(lang) or values.get("en", "")


def family_html(families, lang, t):
    parts = ['<div><h3 id="e-fam">' + esc(t.get("famH", "")) + '</h3>']
    for f in families:
        count = sum(len(rules) for rules in f.get("rules", {}).values())
        dirs = list(dict.fromkeys([p + "/" for paths in f.get("allFolders", {}).values() for p in paths]
                                  + [p + "/" for p in f.get("folders", {}).values()]))
        citations = ''.join('<a class="cite" href="#r%s">[%s]</a>' % (esc(n), esc(n))
                            for n in f.get("references", []))
        parts.append('<h3 id="fam-%s" style="font-size:15px;margin-top:16px">%s</h3><p>%s%s</p>' %
                     (esc(f["id"]), esc(localized(f, "name", lang)), esc(localized(f, "description", lang)),
                      " " + citations if citations else ""))
        parts.append('<p class="sub" style="font-size:13px;margin:0">%s: <code>%s</code> · %s %s%s</p>' %
                     (esc(t.get("famDir", "")), '</code> · <code>'.join(map(esc, dirs)), count,
                      esc(t.get("famRules", "")), ' · ' + esc(t.get("famRoleOwn", "")) if f.get("role") == "own" else ""))
    return ''.join(parts) + '</div>'


def references_html(refs):
    parts = []
    for r in refs:
        url = r["u"]
        link = '<a target="_blank" rel="noopener" href="%s">%s</a>' % (esc(url), esc(re.sub(r'^https?://', '', url)[:64]))
        if r.get("u2"):
            link += ' · <a target="_blank" rel="noopener" href="%s">%s</a>' % (esc(r["u2"]), esc(r.get("l2") or "Addendum"))
        year = '<b>%s</b> · ' % esc(r["y"]) if r.get("y") else ""
        parts.append('<li id="r%s"><span class="n">[%s]</span><span>%s%s<br>%s</span></li>' %
                     (esc(r["n"]), esc(r["n"]), year, esc(r["t"]), link))
    return ''.join(parts)


def insert(template, data, lang, t):
    match = re.search(r'<section id="doku"[^>]*>.*?</section>', template, re.S)
    if not match:
        return template, False
    block = match.group()
    block = EMPTY_TRANSLATION.sub(lambda m: m[1] + esc(t.get(m["key"], "")) + m[4], block)
    doc = data.get("doc", {}).get(lang, "")
    if data.get("docStale", {}).get(lang) and lang in STALE:
        doc = '<p class="sub" style="grid-column:1/-1">' + esc(STALE[lang]) + '</p>' + doc
    doc += family_html(data.get("families", []), lang, t)
    links = data.get("links", {})
    links_parts = [
        '<a target="_blank" rel="noopener" href="https://doi.org/10.5281/zenodo.24037245">' + esc(t.get("linkDoi", "")) + '</a>',
        '<a target="_blank" rel="license" href="https://creativecommons.org/licenses/by/4.0/">' + esc(t.get("linkLicense", "")) + '</a>',
    ]
    if not data.get("preview"):
        links_parts[1:1] = [
            '<a href="' + esc(links.get("data", "data/index.html")) + '">' + esc(t.get("linkData", "")) + '</a>',
            '<a href="' + esc(links.get("zip", "downloads/index.html")) + '">' + esc(t.get("linkZip", "")) + '</a>',
        ]
    links_html = " · ".join(links_parts)
    block = block.replace('<div class="doc" id="doc"></div>', '<div class="doc" id="doc">' + doc + '</div>', 1)
    block = block.replace('<ol class="refs" id="refs"></ol>', '<ol class="refs" id="refs">' + references_html(data.get("refs", [])) + '</ol>', 1)
    block = block.replace('<p class="sub" id="links"></p>', '<p class="sub" id="links">' + links_html + '</p>', 1)
    block = block.replace('<div class="kw" id="kw"></div>', '<div class="kw" id="kw">' + ''.join('<span>' + esc(k) + '</span>' for k in t.get("kw", [])) + '</div>', 1)
    # The hidden panel remains unchanged in an interactive session, but is
    # accessible without JavaScript via an ordinary anchor (and fragments).
    block = '<noscript><style>#doku[hidden]{display:block!important}</style></noscript>' + block
    out = template[:match.start()] + block + template[match.end():]
    out = out.replace('<a href="rules/index.html">', '<a href="#doku">' + esc(t.get("workspaceHelp", "Explanations")) + '</a> · <a href="rules/index.html">', 1)
    return out, True


def insert_domains(template, t):
    marker = '<div id="domains-cards"></div>'
    if marker not in template:
        return template, False
    parts = []
    for group, domains in GROUPS:
        parts.append('<h3 class="dmgroup">' + esc(t.get("domDim" + group, group)) + '</h3><div class="dmgrid">')
        for dom in domains:
            parts.append('<article class="dmcard" id="dom-%s"><h3>%s<span class="tdim"> (%s)</span></h3><p>%s</p></article>' %
                         (esc(dom), esc(t.get("dom_" + dom, dom)), esc(group), t.get("domInfo_" + dom, "")))
        parts.append("</div>")
    out = template.replace(marker, '<div id="domains-cards">' + "".join(parts) + "</div>", 1)
    out = out.replace('<h2 id="domains-title" data-i="domainsH"></h2>',
                      '<h2 id="domains-title" data-i="domainsH">' + esc(t.get("domainsH", "")) + "</h2>", 1)
    out = out.replace('<div class="symintro" id="domains-intro"></div>',
                      '<div class="symintro" id="domains-intro">' + t.get("domainsIntro", "") + "</div>", 1)
    out = out.replace('<h2 id="domains-title"', '<noscript><style>#gebiete[hidden]{display:block!important}</style></noscript><h2 id="domains-title"', 1)
    return out, True
