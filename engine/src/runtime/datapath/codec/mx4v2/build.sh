#!/bin/sh
# build mx4v2 tools (no GPU needed; do not run under the GPU lock)
#   build/mx4v2enc   encoder + CPU verify
#   build/mx4v2_test verify / bench of the engine API (mx4v2_gpu.hip, compiled as the engine does: -O3, no fast-math)
set -e
cd "$(dirname "$0")"
mkdir -p build
nice -n 10 g++ -O3 -march=native -std=c++17 -pthread mx4v2enc.cpp -o build/mx4v2enc
HIPFLAGS="-x hip --offload-arch=gfx1201 -O3 -std=c++17"
nice -n 10 hipcc $HIPFLAGS ${EXTRA} -c mx4v2_gpu.hip -o build/mx4v2_gpu.o
nice -n 10 hipcc $HIPFLAGS ${EXTRA} -I ../../../.. -c ../../../../arch/mx4v2_gemv.hip -o build/mx4v2_gemv.o
nice -n 10 hipcc $HIPFLAGS -march=native -c mx4v2_test.hip -o build/mx4v2_test.o
nice -n 10 hipcc build/mx4v2_gpu.o build/mx4v2_gemv.o build/mx4v2_test.o -lpthread -o build/mx4v2_test
echo BUILD_DONE
