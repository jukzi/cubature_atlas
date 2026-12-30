"""Presentation order of integration domains, grouped by intrinsic dimension."""

GROUPS = (
    ("1D", ("interval",)),
    ("2D", ("triangle", "square", "disk", "sphere", "torus")),
    ("3D", ("tetra", "cube", "pyramid", "prism", "cone", "cylinder", "shell", "ball", "sphere3")),
    ("4D", ("tesseract", "pentatope", "hyperball")),
)
DOMAINS = tuple(domain for _, domains in GROUPS for domain in domains)
DOMAIN_ORDER = {domain: index for index, domain in enumerate(DOMAINS)}
