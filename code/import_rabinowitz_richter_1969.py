"""Import of the square and disk rules of Rabinowitz and Richter (1969) into the family rabinowitz_richter_1969.

P. Rabinowitz, N. Richter: Perfectly symmetric two-dimensional integration formulas with minimal numbers of points.
Math. Comp. 23 (1969) 765-779, doi:10.1090/S0025-5718-1969-0258281-4.  Tables 1 (square [-1,1]^2) and 2 (unit disk) are
imported with the printed 16 digits.  Each row (x, y, w) is a generator: (a, 0) FS has 4 points, (a, a) FS has 4 points,
(r, s) FS has 8 points, (0, 0) is the origin.  This importer covers only Tables 1 and 2. Table 3 (exp(-r^2)) is now supported by the same literature family in plane_gauss; Table 4 (exp(-r)) is not an atlas domain.

    python code/import_rabinowitz_richter_1969.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_paths import domain_directory, family_directory, rule_destination
from rule_io import dumps_rule  # noqa: E402

FAMILY = "rabinowitz_richter_1969"
SOURCE = ("P. Rabinowitz, N. Richter: Perfectly symmetric two-dimensional integration formulas with minimal numbers of points. "
          "Math. Comp. 23 (1969) 765-779, doi:10.1090/S0025-5718-1969-0258281-4, %s (16 digits as printed; the symmetric "
          "points are generated). Retrieved 2026-12-27.")

# (degree, points): rows "x y w"
SQUARE = {
    (9, 20): """.9845398119422523 .0 .0716134247098111
.4888863428423724 .0 .4540903525515453
.9395672874215217 .9395672874215217 .0427846154667780
.8367103250239890 .5073767736746132 .2157558036359328""",
    (11, 25): """.0 .0 .3653795255859022
.7697990683966493 .0 .2442720577517539
1.044402915409813 .0 .0277561655642043
.4134919534491139 .4134919534491139 .3089930361337136
.9357870124405403 .9357870124405403 .0342651038512293
.5756535958404649 .8830255085256902 .1466843776513117""",
    (11, 28): """.8989737240828844 .0 .0176679598882646
.7632367891419969 .0 .2322248008989674
.8949648832822285 .8949648832822285 .0715516745178401
.6322452037101431 .6322452037101431 .2192868905662522
.2797353125538562 .2797353125538562 .2965842326220580
.9602661668053869 .4347413023856830 .0813422207533089""",
    (13, 37): """.0 .0 .2995235559387052
.9909890363004588 .0 .0331100668669073
.6283940712305196 .0 .1802214941550577
.9194861553393097 .9194861553393097 .0391672789603492
.6973201917871096 .6973201917871096 .1387748348777338
.3805687186904865 .3805687186904865 .2268881207335663
.9708504361720127 .6390348393207334 .0365739576550950
.8623637916722844 .3162277660168378 .1169047000557597""",
    (15, 44): """1.315797935069747 .0 -.40980941939297e-5
.9796158388578564 .0 .0414134647558384
.6375456844500517 .0 .1837583771750436
.9346799288936658 .9346799288936658 .0280217865486269
.7662665721615083 .7662665721615083 .0948146979601645
.5138362475917853 .5138362475917853 .1688054053337613
.2211895845055072 .2211895845055072 .1898474000367674
.9769495664551867 .6375975639376926 .0331477474104121
.8607803779721935 .3368688874716777 .1135237357315838""",
    (15, 48): """.9915377816777667 .0 .0301245207981210
.8020163879230440 .0 .0871146840209092
.5648674875232742 .0 .1250080294351494
.9354392392539896 .9354392392539896 .0267651407861666
.7624563338825799 .7624563338825799 .0959651863624437
.2156164241427213 .2156164241427213 .1750832998343375
.9769662659711761 .6684480048977932 .0283136372033274
.8937128379503403 .3735205277617582 .0866414716025093
.6122485619312083 .4078983303613935 .1150144605755996""",
}
DISK = {
    (9, 20, ""): """.8377170225998396 .0 .1851958765246450
.3924393142315810 .0 .2930225148631698
.5505609906724360 .5505609906724360 .2296152967863584
.4249164962326038 .9112013890413142 .0387822376116376""",
    (9, 21, ""): """.0 .0 .0043173954188430
.9499490053854548 .0 .0734867016303473
.4184300297249359 .0 .3295210136662689
.8485281374238570 .8485281374238570 .0046091399966757
.3830079234911947 .7409163950514299 .1883509796247228""",
    (11, 28, "first"): """.9619017737816972 .0 .0513100527123566
.7745966692414835 .0 .1136282065100473
.3287526591967855 .0 .2083682752319387
.4683708939890903 .8112421851755608 .0790679779683282
.3375826402485671 .5847102846637651 .1269778365032246""",
    (11, 28, "second"): """.9669004345445009 .0 .0478396326404247
.7226054070052285 .0 .1597003917456590
.3233163607428629 .0 .2016322022034297
.7036534680827588 .7036534680827588 .0165089733783664
.4638891735186042 .4638891735186042 .1801837855454157
.4135214625627066 .8138386408455507 .0897665889420765""",
    (13, 37, ""): """.0 .0 .1604310638138027
.3879803784555729 .0 .1424323658922069
.9358527527678654 .0 .0556845391070962
.7134059509780893 .0 .1114444717392537
.6759153919798939 .6759153919798939 .0449789946826613
.3835039628013994 .3835039628013994 .1347199228191621
.3464101615137754 .9066277008560241 .0316618826416774
.7106593341863341 .3816598192059473 .0963531689601313""",
    (15, 44, ""): """.2528637970912295 .0 .1252902085642858
.5777289284448234 .0 .1095003911263660
.9897468025114907 .0 .0167126254970435
.8738369566448817 .0 .0662374557963763
.3754168246261542 .3754168246261542 .1274283726817204
.6892993807911362 .6892993807911362 .0261028601843605
.5976143046671968 .5976143046671968 .0660009346611046
.3657908004006625 .8830971113185893 .0425230658266824
.2930307227106603 .7074387449600663 .0815395916164132""",
}


def orbit(x, y):
    if x == 0.0 and y == 0.0:
        return [(0.0, 0.0)]
    if y == 0.0:
        return [(x, 0.0), (-x, 0.0), (0.0, x), (0.0, -x)]
    if x == y:
        return [(sx * x, sy * y) for sx in (1, -1) for sy in (1, -1)]
    return [(sx * a, sy * b) for a, b in ((x, y), (y, x)) for sx in (1, -1) for sy in (1, -1)]


def expand(text):
    nodes = []
    for line in text.splitlines():
        x, y, w = (float(t) for t in line.split())
        for px, py in orbit(x, y):
            nodes.append([px + 0.0, py + 0.0, w])
    return nodes


def main():
    root = os.path.join(HERE, "..")
    jobs = [("square", "C2", k, v) for k, v in SQUARE.items()] + [("disk", "B2", k, v) for k, v in DISK.items()]
    seen = {}
    for domain, tag, key, text in jobs:
        degree, n = key[0], key[1]
        nodes = expand(text)
        assert len(nodes) == n, (domain, key, len(nodes))
        if domain == "square":
            outside = any(abs(x) > 1 or abs(y) > 1 for x, y, w in nodes)
        else:
            outside = any(x * x + y * y > 1 for x, y, w in nodes)
        quality = ("P" if all(w > 0 for x, y, w in nodes) else "N") + ("O" if outside else "I")
        rid = "CA-%s-%02d-%d-%s-RR" % (tag, degree, n, quality)
        k = seen.get(rid, 0)
        seen[rid] = k + 1
        if k:
            rid += "-" + "abcdefgh"[k - 1]
        rule = {"id": rid, "family": FAMILY, "domain": domain, "dimension": 2, "degree": degree, "points": n, "quality": quality,
                "origin": "literature", "method": "taken from the literature (16 digits as printed, symmetric orbits generated), moment equations re-checked by the build",
                "author": "Rabinowitz, Richter", "source": SOURCE % ("Table %d" % (1 if domain == "square" else 2)), "status": "proven",
                "nodes": [[x, y] for x, y, w in nodes], "weights": [w for x, y, w in nodes]}
        d = str(rule_destination(os.path.join(root, "rules"), rule))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, rid + ".json"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(dumps_rule(rule).rstrip("\n") + "\n")
        print(rid, n, "sum w =", sum(w for x, y, w in nodes))


if __name__ == "__main__":
    main()
