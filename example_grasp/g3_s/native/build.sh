#!/bin/bash
# Build the CPU extensions against local, pinned TrajOpt, OSQP, and VAMP sources.
set -euo pipefail
F=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$F/../../../.." && pwd)
DEPS=${G3_BUILD_DEPS:-"$ROOT/runs"}
DEPS=$(cd "$DEPS" && pwd)
DEST=${G3_NATIVE_DIR:-"$ROOT/.moplan-deps"}
mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
H="$DEPS/c4_cpu_2b44/build"
V="$DEPS/vamp_f2d7"
T=$(mktemp -d /tmp/sco2b44.XXXXXXXX)
P=${PYTHON:-$HOME/.conda/envs/dexonomy/bin/python}
cd "$T"
echo "Building in $T"
trap 'rm -rf -- "$T"' EXIT
for a in "$H"/lib/*.deb; do dpkg-deb -x "$a" .; done
tar -xf "$H/osqp.tgz"
tar -xf "$H/qdldl.tgz"
tar -xf "$H/upstream.tgz" --wildcards 'trajopt-master/trajopt_sco/*' 'trajopt-master/trajopt_common/*'
cp -r "$F/tesseract" "$F/cc" "$F/bridge.cpp" .
cmake -S osqp-1.0.0 -B osqp-build -DFETCHCONTENT_SOURCE_DIR_QDLDL="$T/qdldl-0.1.8" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DOSQP_BUILD_SHARED_LIB=OFF -DOSQP_BUILD_DEMO_EXE=OFF -DOSQP_USE_LONG=OFF -DCMAKE_INSTALL_PREFIX="$T/inst"
cmake --build osqp-build -j6 --target install
sed -i "s|/tmp/fail.lp|$T/fail.lp|g" trajopt-master/trajopt_sco/src/optimizers.cpp
mkdir -p obj
printf '%s\n' trajopt-master/trajopt_sco/src/{solver_interface,solver_utils,modeling,expr_ops,expr_vec_ops,optimizers,modeling_utils,num_diff,osqp_interface}.cpp trajopt-master/trajopt_common/src/{clock,stl_to_string}.cpp | xargs -P6 -I% bash -c 'f=%; bash cc -c "$f" -o obj/$(basename "$f" .cpp).o'
bash cc $("$P" -m pybind11 --includes) -shared bridge.cpp obj/*.o inst/lib/libosqpstatic.a -Lusr/lib/x86_64-linux-gnu -ljsoncpp -Wl,-rpath,'$ORIGIN' -o sco_cpu.so
cp -L usr/lib/x86_64-linux-gnu/libjsoncpp.so.25 .
MJ=$("$P" -c 'import mujoco, pathlib; assert mujoco.__version__ == "3.3.3"; print(pathlib.Path(mujoco.__file__).parent)')
common=(-std=c++17 -shared -fPIC -O3 $("$P" -m pybind11 --includes) -I"$MJ/include")
g++ "${common[@]}" "$F/geo.cpp" "$MJ/libmujoco.so.3.3.3" -Wl,-rpath,"$MJ" -o native_geo.so
g++ "${common[@]}" -mavx2 -mfma -fno-strict-aliasing -Wno-ignored-attributes \
    -I"$V/upstream/src/impl" -I"$V/deps/nigh/src" -I"$V/deps/pdqsort" \
    -I"$V/deps/cddlib/lib-src" -Iusr/include/eigen3 "$F/vamp_g3.cpp" \
    "$MJ/libmujoco.so.3.3.3" -Wl,-rpath,"$MJ" -o vamp_g3.so
"$P" -B -c 'import sco_cpu, native_geo, vamp_g3'
cp sco_cpu.so libjsoncpp.so.25 native_geo.so vamp_g3.so "$DEST/"
