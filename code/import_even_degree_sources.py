"""Import mathematical tuples from Wissmann–Becker (1986) and Easwaran et al. (2006).

The former tables are attributed to the original authors in the pinned libMesh
transcription; the latter numbers are from the authors' preprint, Examples 4.3
and 5.2. No foreign source code, refitting, or changes to numeric tokens.
"""
import argparse
import json
from pathlib import Path


TABLES = {
    "CA-C2-04-6-PI-WB86.json": (
        "{\n  \"id\": \"CA-C2-04-6-PI-WB86\",\n  \"domain\": \"square\",\n  \"dimension\": 2,\n  \"family\": \"wissmann_becker_1986\",\n  \"degree\": 4,\n  \"points\": 6,\n  \"quality\": \"PI\",\n  \"origin\": \"literature\",\n  \"status\": \"proposed\",\n  \"author\": \"J. W. Wissmann, T. Becker\",\n  \"source\": \"J. W. Wissmann and T. Becker, Partially Symmetric Cubature Formulas for Even Degrees of Exactness, SIAM J. Numer. Anal. 23 (1986), 676–685, https://doi.org/10.1137/0723043; mathematical table transcription: https://github.com/libMesh/libmesh/blob/bcecf200fc0b576787ac176c9fabe1cbeeaf43d9/src/quadrature/quadrature_monomial_2D.C\",\n  \"reference\": 166,\n  \"license\": \"Original publication terms; mathematical data only, no libMesh source code is reused.\",\n  \"method\": \"Published partially symmetric rule 1 at degree 4; original numerical values from the attributed libMesh table, reflecting x to -x for non-axis nodes without refitting.\"}",
        """[0.0000000000000000e+00, 0.0000000000000000e+00, 1.1428571428571428e+00]
[0.0000000000000000e+00, 9.6609178307929590e-01, 4.3956043956043956e-01]
[8.5191465330460049e-01, 4.5560372783619284e-01, 5.6607220700753210e-01]
[-8.5191465330460049e-01, 4.5560372783619284e-01, 5.6607220700753210e-01]
[6.3091278897675402e-01, -7.3162995157313452e-01, 6.4271900178367668e-01]
[-6.3091278897675402e-01, -7.3162995157313452e-01, 6.4271900178367668e-01]""",
    ),
    "CA-C2-06-10-PI-WB86.json": (
        "{\n  \"id\": \"CA-C2-06-10-PI-WB86\",\n  \"domain\": \"square\",\n  \"dimension\": 2,\n  \"family\": \"wissmann_becker_1986\",\n  \"degree\": 6,\n  \"points\": 10,\n  \"quality\": \"PI\",\n  \"origin\": \"literature\",\n  \"status\": \"proposed\",\n  \"author\": \"J. W. Wissmann, T. Becker\",\n  \"source\": \"J. W. Wissmann and T. Becker, Partially Symmetric Cubature Formulas for Even Degrees of Exactness, SIAM J. Numer. Anal. 23 (1986), 676–685, https://doi.org/10.1137/0723043; mathematical table transcription: https://github.com/libMesh/libmesh/blob/bcecf200fc0b576787ac176c9fabe1cbeeaf43d9/src/quadrature/quadrature_monomial_2D.C\",\n  \"reference\": 166,\n  \"license\": \"Original publication terms; mathematical data only, no libMesh source code is reused.\",\n  \"method\": \"Published partially symmetric rule 2 at degree 6; original numerical values from the attributed libMesh table, reflecting x to -x for non-axis nodes without refitting.\"}",
        """[0.0000000000000000e+00, 8.6983337525005900e-01, 3.9275059096434794e-01]
[0.0000000000000000e+00, -4.7940635161211124e-01, 7.5476288124261053e-01]
[8.6374282634615388e-01, 8.0283751620765670e-01, 2.0616605058827902e-01]
[-8.6374282634615388e-01, 8.0283751620765670e-01, 2.0616605058827902e-01]
[5.1869052139258234e-01, 2.6214366550805818e-01, 6.8999213848986375e-01]
[-5.1869052139258234e-01, 2.6214366550805818e-01, 6.8999213848986375e-01]
[9.3397254497284950e-01, -3.6309658314806653e-01, 2.6051748873231697e-01]
[-9.3397254497284950e-01, -3.6309658314806653e-01, 2.6051748873231697e-01]
[6.0897753601635630e-01, -8.9660863276245265e-01, 2.6956758608606100e-01]
[-6.0897753601635630e-01, -8.9660863276245265e-01, 2.6956758608606100e-01]""",
    ),
    "CA-C2-08-16-PI-WB86.json": (
        "{\n  \"id\": \"CA-C2-08-16-PI-WB86\",\n  \"domain\": \"square\",\n  \"dimension\": 2,\n  \"family\": \"wissmann_becker_1986\",\n  \"degree\": 8,\n  \"points\": 16,\n  \"quality\": \"PI\",\n  \"origin\": \"literature\",\n  \"status\": \"proposed\",\n  \"author\": \"J. W. Wissmann, T. Becker\",\n  \"source\": \"J. W. Wissmann and T. Becker, Partially Symmetric Cubature Formulas for Even Degrees of Exactness, SIAM J. Numer. Anal. 23 (1986), 676–685, https://doi.org/10.1137/0723043; mathematical table transcription: https://github.com/libMesh/libmesh/blob/bcecf200fc0b576787ac176c9fabe1cbeeaf43d9/src/quadrature/quadrature_monomial_2D.C\",\n  \"reference\": 166,\n  \"license\": \"Original publication terms; mathematical data only, no libMesh source code is reused.\",\n  \"method\": \"Published partially symmetric rule 2 at degree 8; original numerical values from the attributed libMesh table, reflecting x to -x for non-axis nodes without refitting.\"}",
        """[0.0000000000000000e+00, 6.5956013196034176e-01, 4.5027677630559029e-01]
[0.0000000000000000e+00, -9.4914292304312538e-01, 1.6657042677781274e-01]
[9.5250946607156228e-01, 7.6505181955768362e-01, 9.8869459933431422e-02]
[-9.5250946607156228e-01, 7.6505181955768362e-01, 9.8869459933431422e-02]
[5.3232745407420624e-01, 9.3697598108841598e-01, 1.5369674714081197e-01]
[-5.3232745407420624e-01, 9.3697598108841598e-01, 1.5369674714081197e-01]
[6.8473629795173504e-01, 3.3365671773574759e-01, 3.9668697607290278e-01]
[-6.8473629795173504e-01, 3.3365671773574759e-01, 3.9668697607290278e-01]
[2.3314324080140552e-01, -7.9583272377396852e-02, 3.5201436794569501e-01]
[-2.3314324080140552e-01, -7.9583272377396852e-02, 3.5201436794569501e-01]
[9.2768331930611748e-01, -2.7224008061253425e-01, 1.8958905457779799e-01]
[-9.2768331930611748e-01, -2.7224008061253425e-01, 1.8958905457779799e-01]
[4.5312068740374942e-01, -6.1373535339802760e-01, 3.7510100114758727e-01]
[-4.5312068740374942e-01, -6.1373535339802760e-01, 3.7510100114758727e-01]
[8.3750364042281223e-01, -8.8847765053597136e-01, 1.2561879164007201e-01]
[-8.3750364042281223e-01, -8.8847765053597136e-01, 1.2561879164007201e-01]""",
    ),
    "CA-B2-06-10-PO-EFP06.json": (
        "{\n  \"id\": \"CA-B2-06-10-PO-EFP06\",\n  \"domain\": \"disk\",\n  \"dimension\": 2,\n  \"family\": \"easwaran_fialkow_petrovic_2006\",\n  \"degree\": 6,\n  \"points\": 10,\n  \"quality\": \"PO\",\n  \"origin\": \"literature\",\n  \"status\": \"proposed\",\n  \"author\": \"C. Easwaran, L. Fialkow, S. Petrović\",\n  \"source\": \"C. Easwaran, L. Fialkow and S. Petrović, Can a minimal degree 6 cubature rule for the disk have all points inside?, J. Comput. Appl. Math. 185 (2006), 144–165, https://doi.org/10.1016/j.cam.2005.02.001; author preprint https://cs.newpaltz.edu/~fialkowl/files/disk10.pdf\",\n  \"reference\": 167,\n  \"license\": \"Original publication terms; mathematical data only.\",\n  \"method\": \"Original author preprint Example 4.3; use real and imaginary parts of the tabulated complex atoms as coordinates and their printed densities directly. No rescaling, refitting or correction.\"}",
        """[6.55358190036050584215, -0.45461134734919122880, 4.99787674016841903155e-7]
[0.377460160853596079677, -0.85047970099245546502, 0.17233042535635923651]
[-0.63774728185466006389, 0.55375797790346956403, 0.30007237744857386176]
[0.040536142246154038554, 0.86086515965431581674, 0.27140951482808930078]
[0.73902762187825758550, -0.23128713932410755117, 0.41368199712240079322]
[-0.055037616622124389525, -0.51789629817736177821, 0.49336826466067161535]
[-0.77661172655481571874, -0.15785899090034694779, 0.38666536428001292860]
[-0.47092520388169095707, -0.82402758522954932607, 0.15102457933153305051]
[-0.0048344828295364545458, 0.20568997559253167978, 0.64347148861000654824]
[0.68246584131955073295, 0.48801404100843079075, 0.30956814216447188665]""",
    ),
    "CA-T2-06-10-PO-EFP06.json": (
        "{\n  \"id\": \"CA-T2-06-10-PO-EFP06\",\n  \"domain\": \"triangle\",\n  \"dimension\": 2,\n  \"family\": \"easwaran_fialkow_petrovic_2006\",\n  \"degree\": 6,\n  \"points\": 10,\n  \"quality\": \"PO\",\n  \"origin\": \"literature\",\n  \"status\": \"proposed\",\n  \"author\": \"C. Easwaran, L. Fialkow, S. Petrović\",\n  \"source\": \"C. Easwaran, L. Fialkow and S. Petrović, Can a minimal degree 6 cubature rule for the disk have all points inside?, J. Comput. Appl. Math. 185 (2006), 144–165, https://doi.org/10.1016/j.cam.2005.02.001; author preprint https://cs.newpaltz.edu/~fialkowl/files/disk10.pdf\",\n  \"reference\": 167,\n  \"license\": \"Original publication terms; mathematical data only.\",\n  \"method\": \"Original author preprint Example 5.2; use real and imaginary parts of the tabulated complex atoms as coordinates and their printed densities directly. No rescaling, refitting or correction.\"}",
        """[0.86667628720079301151, 0.07565405977346918862, 0.02826400957658927345]
[-0.16959879307066449318, 1.34523523125896786049, 0.00021370477251372711]
[0.05927026719750294040, 0.07617418467670494201, 0.02909817601047829277]
[0.06890478116563815633, 0.36813220156515319208, 0.06288800576793462391]
[0.62498728609879507225, 0.08046360474525314117, 0.06222407211501817460]
[0.56487264160193274429, 0.36628298135039822008, 0.06259128786741222565]
[0.04829035703162200822, 0.75523777384946982045, 0.04351501958940286419]
[0.29905130978726442711, 0.08067235417378553980, 0.06271506654532347954]
[0.19942329544123185279, 0.75260530151089574366, 0.04330246574148926867]
[0.30813310095840269271, 0.38433159886604123853, 0.10518819201383807011]""",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", choices=sorted(TABLES), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    header, table = TABLES[args.rule]
    metadata = json.loads(header)
    rows = ["    " + line for line in table.splitlines()]
    text = json.dumps(metadata, indent=2, ensure_ascii=False)[:-2] + ',\n  "nodes": [\n' + ",\n".join(rows) + "\n  ]\n}\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
