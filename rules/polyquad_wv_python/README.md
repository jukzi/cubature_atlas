# Polyquad WV (Python)

This own-rule family is for newly computed symmetric positive-interior rules
from the standalone Python adaptation of the Witherden–Vincent Polyquad
method. It is separate from the C++ family `polyquad_wv`, the published
literature family `witherden_vincent_2015`, and the unrelated LMSD Python
Polyquad family `polyquad`.

See [the Python solver documentation](../../code/POLYQUAD_WV_PYTHON.md) for
installation, reproducible searches, exact compact orbit replay, licensing,
and matched-start benchmarking. The generator writes proposed candidate
JSONs and applies the Atlas numerical moment and PI checks. Existing
interval-proof CI remains authoritative; the generator does not create
proofs.
