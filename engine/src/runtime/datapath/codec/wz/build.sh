#!/bin/sh
# build wz (no GPU needed; do not run under the GPU lock). Engine source root (src/) = ../../../..
#   build/wz   scan / test / pack / unpack / verify / stats / dump (see wz_main.hip)
set -e
cd "$(dirname "$0")"
mkdir -p build
SRC=../../../..
CXX="nice -n 10 hipcc -O3 -march=native -std=c++17 -I $SRC"
HIPFLAGS="-x hip --offload-arch=gfx1201 -O3 -std=c++17 -I $SRC"
$CXX -c ../ggz/ggz.cpp -o build/ggz.o &
$CXX -c wz.cpp -o build/wz.o &
$CXX -c detect.cpp -o build/detect.o &
$CXX -c $SRC/core/gguf.cpp -o build/gguf.o &
$CXX -c $SRC/core/common.cpp -o build/common.o &
nice -n 10 hipcc $HIPFLAGS ${EXTRA} -c ../ggz/ggz_gpu.hip -o build/ggz_gpu.o &
nice -n 10 hipcc $HIPFLAGS ${EXTRA} -march=native -c wz_main.hip -o build/wz_main.o &
wait
nice -n 10 hipcc build/ggz.o build/wz.o build/detect.o build/gguf.o build/common.o build/ggz_gpu.o build/wz_main.o -lpthread -o build/wz
echo BUILD_DONE
