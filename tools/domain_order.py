"""Presentation order of integration domains, grouped by intrinsic dimension."""

GROUPS = (
    ("1D", ("interval", "line_gauss")),
    ("2D", ("triangle", "square", "disk", "sphere", "torus", "plane_gauss")),
    ("3D", ("tetra", "cube", "pyramid", "prism", "cone", "cylinder", "shell", "ball", "sphere3", "space_gauss")),
    ("4D", ("tesseract", "pentatope", "hyperball", "hyperspace_gauss")),
)
DOMAINS = tuple(domain for _, domains in GROUPS for domain in domains)
DOMAIN_ORDER = {domain: index for index, domain in enumerate(DOMAINS)}
