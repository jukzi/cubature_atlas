# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a shape-specific orbit-column-cached Witherden–Vincent Polyquad CLI.

The embedded patch and C++ adapter derive from GPL-3.0-or-later Polyquad
(Copyright 2014 Freddie Witherden). Upstream is not bundled; the exact pinned
Git checkout, Eigen headers and an original CLI executable are supplied by the
caller. Only eval uses the cache; all other actions use the supplied CLI.
"""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

UPSTREAM = "17da45536a1d4c33e61801a901a40685a41c3a6c"
SHAPES = {
    "hex": ("Hex", "Hex"),
    "quad": ("Quad", "Quad"),
    "tet": ("Tet", "Tet"),
    "tri": ("Triangle", "Tri"),
}
LICENSE_HEADER = "// SPDX-License-Identifier: GPL-3.0-or-later\n"
FALLBACK_LINE = ('auto path=std::filesystem::canonical(argv[0]).parent_path()/'
                 '\"polyquad-pos-eval\";')

# Exact tested patch; upstream copyright and GPL terms stay in its header.
PATCH = r"""--- a/src/shapes/base.hpp
+++ b/src/shapes/base.hpp
@@ -152,6 +152,8 @@
     mutable MatrixPtsT pts_;
     mutable MatrixObatT obat_;
     mutable MatrixXT A_;
+    VectorXT cached_args_;
+    bool cache_valid_ = false;
     mutable VectorXT b_;
     mutable VectorXT wts_;
 };
@@ -169,8 +171,7 @@
     orbits_ = orbits;
 
     // Pre-allocate some scratch space
-    pts_.resize(npts(), Ndim);
-    obat_.resize(nbfn(), npts());
+    cache_valid_ = false;
     A_.resize(nbfn(), nwts());
     b_.resize(nbfn());
     wts_.resize(nwts());
@@ -368,17 +369,32 @@
 {
     const Derived& derived = static_cast<const Derived&>(*this);
 
-    derived.expand(args, pts_);
-    derived.eval_orthob(pts_, obat_);
-
-    for (int i = 0, poff = 0, coff = 0; i < Norbits; ++i)
-    {
-        int pinc = derived.npts_for_orbit[i];
-
-        for (int j = 0; j < orbits_(i); ++j, ++coff, poff += pinc)
+    // An orbit column depends only on its own arguments. NumericalDiff
+    // perturbs one argument at a time; retain other columns exactly.
+    for (int i = 0, aoff = 0, coff = 0; i < Norbits; ++i)
+    {
+        const int pinc = derived.npts_for_orbit[i];
+        const int ainc = derived.narg_for_orbit[i];
+
+        for (int j = 0; j < orbits_(i); ++j, ++coff, aoff += ainc)
+        {
+            bool changed = !cache_valid_;
+            for (int k = 0; !changed && k < ainc; ++k)
+                changed = (args(aoff+k) != cached_args_(aoff+k));
+            if (!changed)
+                continue;
+
+            pts_.resize(pinc, Ndim);
+            obat_.resize(nbfn(), pinc);
+            derived.expand_orbit(i, aoff, 0, args, pts_);
+            derived.eval_orthob(pts_, obat_);
+
             for (int l = 0; l < A_.rows(); ++l)
-                A_(l, coff) = obat_.block(l, poff, 1, pinc).sum();
-    }
+                A_(l, coff) = obat_.block(l, 0, 1, pinc).sum();
+        }
+    }
+    cached_args_ = args;
+    cache_valid_ = true;
 
     // Compute the optimal set of weights
     wts_.noalias() = A_.householderQr().solve(b_);
"""

DRIVER_TEMPLATE = r"""// @LABEL@-only CLI adapter around official Polyquad @DOMAIN@Domain and BaseDomain.
#include "shapes/@SHAPE@.hpp"
#include <iostream>
#include <string>
#include <filesystem>
#include <unistd.h>
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    // Preserve official expansion and other actions, without modifying them.
    if (std::string(argv[1]) != "eval") {
        auto path=std::filesystem::canonical(argv[0]).parent_path()/"polyquad-pos-eval";
        execv(path.c_str(),argv); return 2;
    }
    int q=-1, maxfev=1000000, outprec=17;
    bool positive=false, refine=false;
    std::string shape;
    for(int i=2;i<argc;++i) {
        std::string a=argv[i];
        if(a=="-q" || a=="--qdeg") q=std::stoi(argv[++i]);
        else if(a=="-m" || a=="--maxfev") maxfev=std::stoi(argv[++i]);
        else if(a=="-s" || a=="--shape") shape=argv[++i];
        else if(a=="-p" || a=="--positive") positive=true;
        else if(a=="-r" || a=="--refine") refine=true;
        else if(a=="-P" || a=="--output-prec") outprec=std::stoi(argv[++i]);
        else if(a=="-t" || a=="--tol") ++i; // as in official eval, parsed but unused
        else return 2;
    }
    if(shape!="@SHAPE@" || q<0) return 2;
    using D=polyquad::@DOMAIN@Domain<double>;
    D dom;
    while(true) {
        D::VectorOrb orb;
        if(!(std::cin>>orb(0))) break;
        for(int i=1;i<orb.size();++i) if(!(std::cin>>orb(i))) return 2;
        dom.configure(q,positive,orb);
        D::VectorXT args=D::VectorXT::Zero(dom.ndof());
        for(int i=0;i<args.size();++i) if(!(std::cin>>args(i))) return 2;
        D::VectorXT resid(dom.nbfn());
        dom.wts(args,&resid);
        double norm=resid.norm();
        std::cout<<"# Rule degree: "<<q<<"\n# Residual norm: "<<norm<<"\n"<<std::flush;
        if(refine) {
            dom.seed(args);
            std::tie(norm,args)=dom.minimise(maxfev);
            std::cout<<"# Refined residual norm: "<<norm<<"\n";
        }
        const Eigen::IOFormat fmt(outprec,Eigen::DontAlignCols);
        std::cout<<orb.transpose().format(fmt)<<"\n"<<args.format(fmt)<<"\n"<<std::flush;
    }
}
"""


def legacy_driver(shape):
    """Render the validated adapter before the explicit fallback-path change."""
    label, domain = SHAPES[shape]
    return (DRIVER_TEMPLATE.replace("@LABEL@", label)
            .replace("@DOMAIN@", domain).replace("@SHAPE@", shape))


def render_driver(shape, stock_binary):
    """Render the validated adapter with an explicit absolute stock fallback."""
    source = legacy_driver(shape)
    if source.count(FALLBACK_LINE) != 1:
        raise ValueError("Internal adapter fallback marker mismatch")
    # JSON string escaping also supplies a valid C++ UTF-8 string literal.
    literal = json.dumps(str(Path(stock_binary).resolve()), ensure_ascii=False)
    replacement = f"auto path=std::filesystem::path({literal});"
    return LICENSE_HEADER + source.replace(FALLBACK_LINE, replacement)


def command(args, **kwargs):
    return subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def pinned_sources(checkout, destination):
    """Export tracked sources at the verified commit, never edit the checkout."""
    head = command(["git", "-C", checkout, "rev-parse", "HEAD"],
                   capture_output=True, text=True).stdout.strip()
    if head != UPSTREAM:
        raise ValueError(f"Expected Polyquad HEAD {UPSTREAM}, found {head}")
    raw = command(["git", "-C", checkout, "archive", UPSTREAM, "src"],
                  capture_output=True).stdout
    # Extract only ordinary files under src from this pinned archive.
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for member in archive.getmembers():
            name = Path(member.name)
            if (name.is_absolute() or ".." in name.parts or not name.parts
                    or name.parts[0] != "src"):
                raise ValueError(f"Unexpected source archive path: {member.name}")
            target = destination / name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"Cannot read {member.name}")
                with stream, target.open("wb") as output:
                    shutil.copyfileobj(stream, output)
            else:
                raise ValueError(f"Unexpected source archive entry: {member.name}")
    # git apply fails closed if the original context does not match exactly.
    command(["git", "apply", "--check", "-"], cwd=destination,
            input=PATCH, text=True)
    command(["git", "apply", "-"], cwd=destination, input=PATCH, text=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True,
                        help="external PyFR/Polyquad checkout at the pinned commit")
    parser.add_argument("--eigen-include", type=Path, required=True,
                        help="directory containing Eigen/ and unsupported/Eigen/")
    parser.add_argument("--stock-binary", type=Path, required=True,
                        help="original Polyquad executable used for non-eval actions")
    parser.add_argument("--shape", choices=SHAPES, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="local output executable (do not commit it)")
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"),
                        help="C++17 compiler executable (default CXX or c++)")
    parser.add_argument("--force", action="store_true", help="replace existing output")
    args = parser.parse_args(argv)
    checkout = args.upstream.resolve()
    eigen = args.eigen_include.resolve()
    stock = args.stock_binary.resolve()
    output = args.out.resolve()
    if not (eigen / "Eigen/Dense").is_file() or not (eigen / "unsupported/Eigen").is_dir():
        parser.error("--eigen-include must contain Eigen/Dense and unsupported/Eigen/")
    if not stock.is_file() or not os.access(stock, os.X_OK):
        parser.error("--stock-binary must be an executable file")
    if output == stock:
        parser.error("--out cannot overwrite the stock fallback")
    if output.exists() and not args.force:
        parser.error("--out exists; use --force to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        # A separate source tree keeps even a dirty upstream worktree untouched.
        with tempfile.TemporaryDirectory(prefix="polyquad-wv-cache-") as work:
            root = Path(work)
            pinned_sources(checkout, root)
            driver = root / "driver.cpp"
            driver.write_text(render_driver(args.shape, stock), encoding="utf-8")
            binary = root / "polyquad-cache"
            command([args.cxx, "-std=c++17", "-O3", "-march=native", "-DNDEBUG",
                     f"-I{root / 'src'}", f"-I{eigen}", f"-I{eigen / 'unsupported'}",
                     driver, "-o", binary])
            # Compile and publish separately so a failed build leaves old output intact.
            with tempfile.TemporaryDirectory(prefix=".polyquad-wv-cache-",
                                             dir=output.parent) as staged:
                built = Path(staged) / "polyquad-cache"
                shutil.copy2(binary, built)
                if args.force:
                    os.replace(built, output)
                else:
                    os.link(built, output)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Build failed: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
