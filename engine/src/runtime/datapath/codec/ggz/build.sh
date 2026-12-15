#!/bin/sh
# build ggz tools (no GPU needed; do not run under the GPU lock). Engine source root (src/) = ../../../..
#   build/ggz_test   encode + CPU verify + GPU verify / bench over a GGUF file
set -e
cd "$(dirname "$0")"
mkdir -p build
SRC=../../../..
HIPFLAGS="-x hip --offload-arch=gfx1201 -O3 -std=c++17 -I $SRC"
nice -n 10 hipcc -O3 -march=native -std=c++17 -I $SRC -c ggz.cpp -o build/ggz.o
nice -n 10 hipcc -O3 -march=native -std=c++17 -I $SRC -c $SRC/core/gguf.cpp -o build/gguf.o
nice -n 10 hipcc -O3 -march=native -std=c++17 -I $SRC -c $SRC/core/common.cpp -o build/common.o
nice -n 10 hipcc $HIPFLAGS ${EXTRA} -c ggz_gpu.hip -o build/ggz_gpu.o
nice -n 10 hipcc $HIPFLAGS ${EXTRA} -march=native -c ggz_test.hip -o build/ggz_test.o
nice -n 10 hipcc build/ggz.o build/gguf.o build/common.o build/ggz_gpu.o build/ggz_test.o -lpthread -o build/ggz_test
echo BUILD_DONE
