cmake_minimum_required(VERSION 3.24)
if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER hipcc)
endif()
# Windows: the ROCm LLVM clang++ (GNU-style driver, MSVC ABI) from the HIP SDK, in a Visual Studio build environment
# (MSVC headers and libraries, Windows SDK)
project(korat_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# GPU targets (';'-separated). The kernels are RDNA4 (gfx12) code. gfx12-generic is one code object for every RDNA4
# processor: gfx1201 = RX 9070 XT / 9070 / 9070 GRE / AI PRO R9700 / R9600D, gfx1200 = RX 9060 XT / 9060. Its instructions
# are byte-identical to a gfx1200 or gfx1201 build (2026-12-12, clang 21, every arch/*.hip); only code-object layout
# offsets differ. It needs code object v6 (the default here). Only the RX 9070 XT has run it (other parts: emulated on
# it with KORAT_EMU_GPU, device/gpu.h).
set(GPU_ARCH "gfx12-generic" CACHE STRING "AMDGPU targets")
set(OFFLOAD "")
foreach(a ${GPU_ARCH})
  string(APPEND OFFLOAD " --offload-arch=${a}")
endforeach()
string(STRIP "${OFFLOAD}" OFFLOAD)

set(HIP_FLAGS "-x hip ${OFFLOAD} -ffast-math -fno-finite-math-only -munsafe-fp-atomics -Wno-unused-result")
set(HOST_FLAGS "-x hip ${OFFLOAD} -Wno-unused-result")
# trunk host code: no GPU target at all (nothing of it runs on the GPU; the host code is what it was with one)
set(TRUNK_FLAGS "-x hip --cuda-host-only -Wno-unused-result")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
if(WIN32)
  # one C runtime for the programs, the module and the GPU runtime: the DLL one (/MD), so objects (std::string,
  # exceptions, FILE*, CRT descriptors) cross the module boundary
  string(APPEND CMAKE_CXX_FLAGS " -fms-runtime-lib=dll -Wno-ignored-attributes")
  if(CMAKE_CROSSCOMPILING)
    # cross-built on Linux (cmake/win-cross.cmake): HIP headers and device libraries are those the compiler finds as
    # in the Linux build (no --rocm-path), so the GPU code is the Linux module's; the Windows HIP runtime (bin/: the
    # DLLs, lib/: amdhip64.lib) and compiler-rt's builtins come from the sysroot
    set(HIP_RT_DIR "${WIN_SYSROOT}/hip")
    # the device side as on Linux: 4-byte wchar_t (its device libraries are built so; Windows' 2-byte one is the host
    # side's, and no GPU code uses wchar_t), and strict aliasing (clang drops it for MSVC targets as MSVC has none:
    # without type-based alias analysis kernels lose merged loads / stores)
    string(APPEND CMAKE_CXX_FLAGS " -Xarch_device -fno-short-wchar -Xarch_device -fstrict-aliasing")
  else()
    # ROCM_PATH: the HIP SDK (bin/amdhip64_*.dll, lib/amdhip64.lib, include/hip, lib/llvm/amdgcn/bitcode)
    set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "HIP SDK root")
    if(NOT ROCM_PATH)
      message(FATAL_ERROR "set ROCM_PATH to the HIP SDK")
    endif()
    file(TO_CMAKE_PATH "${ROCM_PATH}" ROCM_PATH)
    set(HIP_RT_DIR "${ROCM_PATH}")
    string(APPEND CMAKE_CXX_FLAGS " --rocm-path=${ROCM_PATH}")
    # the device libraries: <ROCM_PATH>/amdgcn/bitcode (AMD HIP SDK) or next to the SDK's LLVM (TheRock's rocm-sdk-core)
    if(NOT EXISTS "${ROCM_PATH}/amdgcn/bitcode" AND EXISTS "${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
      string(APPEND CMAKE_CXX_FLAGS " --rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
    endif()
  endif()
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
  # nlohmann/json: a folder holding nlohmann/json.hpp (Linux: the system's)
  set(JSON_INCLUDE "" CACHE PATH "folder with nlohmann/json.hpp")
  if(JSON_INCLUDE)
    include_directories(${JSON_INCLUDE})
  endif()
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fuse-ld=lld")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fuse-ld=lld")
endif()
# programs find the GPU module next to them in the build tree ($ORIGIN); a backend version puts the module of the
# machine's GPU on LD_LIBRARY_PATH instead (with the GPU runtime it carries). No build paths go into the binaries.
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
set(CMAKE_INSTALL_RPATH "\$ORIGIN")
# Windows: the same halves; the module is korat-gpu.dll, which also forwards the HIP runtime's functions to the runtime
# DLL it carries (cmake/win_def.py), so a trunk program imports only from korat-gpu.dll. Programs delay-load it and
# core/os.cpp loads it from KORAT_GPU_MODULE (the backend sets it to the module of the machine's GPU) with its own
# folder first in the DLL search, never the system's amdhip64 (the AMD driver installs one).

# ---- two halves (src/README.md) ----
# GPU module, libkorat-gpu.so: everything built for a GPU target. The device branch keys (device), the kernels and their
#   launchers (arch), the launch plans (runtime/sched) and the codecs' GPU decoders. One module per GPU family (this
#   build: GPU_ARCH); its package carries the GPU runtime it was built against, next to it.
# trunk, korat-engine (and korat-llm, korat-ds4, the tools): host code only. Formats, runtime (streams, VRAM, scratch),
#   the data path, models and pipelines. It reaches the GPU through the module's entry points and the HIP runtime API,
#   names no GPU runtime itself (DT_NEEDED is libkorat-gpu.so, the HIP runtime comes in with it) and is the same for
#   every GPU family: one trunk per OS. A run loads exactly one module, so modules for other GPUs cost nothing.
# The split costs nothing at run time: the kernels and the host code are compiled as before; a call into the module is
# a PLT call instead of a direct one (a few ns, next to a kernel launch's microseconds).

# common: logging, errors, half floats (trunk; the module's logging goes through the trunk's)
# os: files, mappings, memory status and the OS's GPU memory budgets (Linux / Windows, core/os.h)
add_library(korat_common STATIC ${CMAKE_SOURCE_DIR}/src/core/common.cpp ${CMAKE_SOURCE_DIR}/src/core/os.cpp)
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/core/common.cpp ${CMAKE_SOURCE_DIR}/src/core/os.cpp PROPERTIES
                            COMPILE_FLAGS "${TRUNK_FLAGS}")
target_include_directories(korat_common PUBLIC ${CMAKE_SOURCE_DIR}/src)
if(WIN32)
  # compiler-rt's builtins (libgcc's part on Linux): half-float conversions, __builtin_cpu_supports; MSVC has none
  if(CMAKE_CROSSCOMPILING)
    set(CLANG_RT_BUILTINS "${HIP_RT_DIR}/lib/clang_rt.builtins-x86_64.lib")
  else()
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -rtlib=compiler-rt -print-libgcc-file-name OUTPUT_VARIABLE CLANG_RT_BUILTINS
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
  if(NOT EXISTS "${CLANG_RT_BUILTINS}")
    message(FATAL_ERROR "no compiler-rt builtins library next to ${CMAKE_CXX_COMPILER} (${CLANG_RT_BUILTINS})")
  endif()
  target_link_libraries(korat_common PUBLIC dxgi "${CLANG_RT_BUILTINS}")
else()
  target_link_libraries(korat_common PUBLIC pthread)
endif()

# module, device: which GPU runs (gpu) and which targets this module has code for
file(GLOB DEVICE_SOURCES ${CMAKE_SOURCE_DIR}/src/device/*.cpp)
set_source_files_properties(${DEVICE_SOURCES} PROPERTIES COMPILE_FLAGS "${HOST_FLAGS}")
string(REPLACE ";" "," GPU_ARCH_CSV "${GPU_ARCH}")
set_property(SOURCE ${CMAKE_SOURCE_DIR}/src/device/gpu.cpp APPEND PROPERTY COMPILE_DEFINITIONS KORAT_GPU_ARCHS="${GPU_ARCH_CSV}")
add_library(korat_device STATIC ${DEVICE_SOURCES})
target_include_directories(korat_device PUBLIC ${CMAKE_SOURCE_DIR}/src)

# module, arch: the RDNA4 kernels of each block and their launchers (which variant runs is the plan's: runtime/sched)
file(GLOB ARCH_SOURCES ${CMAKE_SOURCE_DIR}/src/arch/*.hip)
set_source_files_properties(${ARCH_SOURCES} PROPERTIES LANGUAGE CXX COMPILE_FLAGS "${HIP_FLAGS}")
# Vidu S3 follows the official rounding (IEEE division, unfused RoPE products): no fast-math, no FMA contraction
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/arch/vidu.hip PROPERTIES COMPILE_FLAGS
                            "-x hip ${OFFLOAD} -ffp-contract=off -Wno-unused-result")
# the Vidu Refiner window kernels keep the flags they had in models/vidu_refiner.cpp
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/arch/vidu_ref.hip PROPERTIES COMPILE_FLAGS "${HOST_FLAGS}")
# exact IEEE arithmetic (bit-identical to former host loops): no fast-math, no FMA contraction
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/arch/ksr_tile.hip PROPERTIES COMPILE_FLAGS
                            "-x hip ${OFFLOAD} -ffp-contract=off -Wno-unused-result")
# DeepSeek-V4.1 kernels follow the official numerics (IEEE division in the FP4 / FP8 fake quantisation, exact
# ties): no fast-math
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/arch/ds4.hip ${CMAKE_SOURCE_DIR}/src/arch/ds4_dec.hip PROPERTIES COMPILE_FLAGS
                            "-x hip ${OFFLOAD} -Wno-unused-result")
# the fused mx4v2 decode + GEMV is the codec's kernel (exact IEEE code): compiled like it
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/arch/mx4v2_gemv.hip PROPERTIES COMPILE_FLAGS
                            "-x hip ${OFFLOAD} -O3 -Wno-unused-result")
add_library(korat_arch STATIC ${ARCH_SOURCES})
target_include_directories(korat_arch PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(korat_arch PUBLIC korat_device)

# module, runtime/sched: the launch plans (which variant of a block's kernels runs, splits, paths by rows); host code
# only, no arch objects (test_tune links it alone)
file(GLOB SCHED_SOURCES ${CMAKE_SOURCE_DIR}/src/runtime/sched/*.cpp)
set_source_files_properties(${SCHED_SOURCES} PROPERTIES COMPILE_FLAGS "${HOST_FLAGS}")
add_library(korat_sched STATIC ${SCHED_SOURCES})
target_include_directories(korat_sched PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(korat_sched PUBLIC korat_device)

# module, the codecs' GPU decoders (the data path keeps their host halves)
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/runtime/datapath/codec/x16_gpu.hip PROPERTIES LANGUAGE CXX
                            COMPILE_FLAGS "${HIP_FLAGS}")
# the mx4v2 decoder is exact IEEE code: no fast-math
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/runtime/datapath/codec/mx4v2/mx4v2_gpu.hip PROPERTIES LANGUAGE CXX
                            COMPILE_FLAGS "-x hip ${OFFLOAD} -O3 -Wno-unused-result")
add_library(korat_codec_gpu STATIC ${CMAKE_SOURCE_DIR}/src/runtime/datapath/codec/x16_gpu.hip
            ${CMAKE_SOURCE_DIR}/src/runtime/datapath/codec/mx4v2/mx4v2_gpu.hip)
target_include_directories(korat_codec_gpu PUBLIC ${CMAKE_SOURCE_DIR}/src)

set_target_properties(korat_device korat_arch korat_sched korat_codec_gpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/gpu_module.cpp PROPERTIES COMPILE_FLAGS "${HOST_FLAGS}")
if(WIN32)
  # a DLL imports nothing from the program that loads it: the module has its own copy of the formatting / logging
  # helpers (core/common.cpp: no state but a lock around each line; both write through the one C runtime's stderr)
  add_library(korat_gpu SHARED ${CMAKE_SOURCE_DIR}/src/gpu_module.cpp ${CMAKE_SOURCE_DIR}/src/core/common.cpp
              ${CMAKE_BINARY_DIR}/korat-gpu.def)
  target_link_libraries(korat_gpu PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,korat_device,korat_arch,korat_sched,korat_codec_gpu>")
  target_link_options(korat_gpu PRIVATE --hip-link)
  # amdhip64.lib by name: --hip-link adds it only with the standard libraries, which CMake's link line leaves out
  target_link_directories(korat_gpu PRIVATE "${HIP_RT_DIR}/lib")
  target_link_libraries(korat_gpu PRIVATE amdhip64)
  # exports: every function of the module's libraries, and the HIP runtime's functions forwarded to its DLL (a
  # program's references to inline functions never reach them: an object defines each inline function it calls)
  file(GLOB HIP_RUNTIME_DLL "${HIP_RT_DIR}/bin/amdhip64_*.dll")
  list(GET HIP_RUNTIME_DLL 0 HIP_RUNTIME_DLL)
  if(NOT LLVM_BIN)
    get_filename_component(LLVM_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/korat-gpu.def
                     COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/cmake/win_def.py ${LLVM_BIN} ${CMAKE_BINARY_DIR}/korat-gpu.def
                             korat-gpu.dll ${HIP_RUNTIME_DLL} $<TARGET_FILE:korat_device> $<TARGET_FILE:korat_arch>
                             $<TARGET_FILE:korat_sched> $<TARGET_FILE:korat_codec_gpu>
                     DEPENDS ${CMAKE_SOURCE_DIR}/cmake/win_def.py korat_device korat_arch korat_sched korat_codec_gpu VERBATIM)
  # the GPU runtime the module was built against, next to it (the build tree runs like a package: never the AMD
  # driver's amdhip64 in System32)
  # (amdhip64 finds amd_comgr next to itself; AMD.ROCM.Comgr.MANIFEST is the private assembly its manifest names)
  file(GLOB HIP_RUNTIME_DLLS "${HIP_RT_DIR}/bin/amdhip64_*.dll" "${HIP_RT_DIR}/bin/amd_comgr*.dll"
       "${HIP_RT_DIR}/bin/rocm_kpack*.dll" "${HIP_RT_DIR}/bin/*.MANIFEST")
  add_custom_command(TARGET korat_gpu POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different ${HIP_RUNTIME_DLLS}
                     $<TARGET_FILE_DIR:korat_gpu> VERBATIM)
else()
  add_library(korat_gpu SHARED ${CMAKE_SOURCE_DIR}/src/gpu_module.cpp)
  target_link_libraries(korat_gpu PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,korat_device,korat_arch,korat_sched,korat_codec_gpu>")
  # calls inside the module stay direct; logging (log_msg, strf) is the trunk's, so the module is loaded by one
  target_link_options(korat_gpu PRIVATE -Wl,-Bsymbolic-functions)
endif()
target_include_directories(korat_gpu INTERFACE ${CMAKE_SOURCE_DIR}/src)
set_target_properties(korat_gpu PROPERTIES OUTPUT_NAME korat-gpu)
# the module's link interface for trunk programs (iface/libkorat-gpu.so, never loaded): the same code under the module's
# name, linked without the HIP runtime and with a stand-in for each HIP runtime function (cmake/hip_stubs.sh). A trunk
# program links against it, so the linker checks all its calls while it names only libkorat-gpu.so; at run time it
# loads the real module, and its HIP calls bind to the HIP runtime the module brings.
if(WIN32)
  # the import library korat-gpu.lib is the link interface (the HIP functions are among its exports)
  add_library(korat_gpu_iface INTERFACE)
  target_link_libraries(korat_gpu_iface INTERFACE korat_gpu)
else()
find_library(HIP_RUNTIME_LIB NAMES amdhip64 REQUIRED)
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/hip_stubs.cpp
                   COMMAND ${CMAKE_SOURCE_DIR}/cmake/hip_stubs.sh ${HIP_RUNTIME_LIB} ${CMAKE_BINARY_DIR}/hip_stubs.cpp
                   DEPENDS ${CMAKE_SOURCE_DIR}/cmake/hip_stubs.sh ${HIP_RUNTIME_LIB} VERBATIM)
set_source_files_properties(${CMAKE_BINARY_DIR}/hip_stubs.cpp PROPERTIES COMPILE_FLAGS "-x c++")
add_library(korat_gpu_iface SHARED ${CMAKE_SOURCE_DIR}/src/gpu_module.cpp ${CMAKE_BINARY_DIR}/hip_stubs.cpp)
target_link_libraries(korat_gpu_iface PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,korat_device,korat_arch,korat_sched,korat_codec_gpu>")
target_include_directories(korat_gpu_iface INTERFACE ${CMAKE_SOURCE_DIR}/src)
target_link_options(korat_gpu_iface PRIVATE -no-hip-rt -Wl,-Bsymbolic-functions)
set_target_properties(korat_gpu_iface PROPERTIES OUTPUT_NAME korat-gpu LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/iface)
add_dependencies(korat_gpu_iface korat_gpu)
endif()

# trunk, runtime: GPU selection, streams and VRAM (runtime.cpp), the operator entry points (ops.h, header-only) and the
# data path: storage / host / VRAM transfers (pinned memory, uploader, IO pool), MoE expert tiers and the codecs' host
# halves
file(GLOB RUNTIME_SOURCES ${CMAKE_SOURCE_DIR}/src/runtime/*.cpp ${CMAKE_SOURCE_DIR}/src/runtime/datapath/*.cpp
     ${CMAKE_SOURCE_DIR}/src/runtime/datapath/moe/*.cpp ${CMAKE_SOURCE_DIR}/src/runtime/datapath/codec/*.cpp)
set_source_files_properties(${RUNTIME_SOURCES} PROPERTIES COMPILE_FLAGS "${TRUNK_FLAGS}")
add_library(korat_runtime STATIC ${RUNTIME_SOURCES})
target_include_directories(korat_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(korat_runtime PUBLIC korat_gpu_iface korat_common)

# models, pipelines, file formats
file(GLOB CORE_SOURCES ${CMAKE_SOURCE_DIR}/src/core/safetensors.cpp ${CMAKE_SOURCE_DIR}/src/core/gguf.cpp ${CMAKE_SOURCE_DIR}/src/core/pth.cpp ${CMAKE_SOURCE_DIR}/src/models/*.cpp
     ${CMAKE_SOURCE_DIR}/src/pipeline/*.cpp)
set_source_files_properties(${CORE_SOURCES} PROPERTIES COMPILE_FLAGS "${TRUNK_FLAGS}")
add_library(korat_core STATIC ${CORE_SOURCES})
target_include_directories(korat_core PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(korat_core PUBLIC korat_runtime korat_gpu_iface korat_common)

# a trunk program: linked against the module's interface without a HIP runtime of its own (-no-hip-rt); check_trunk.sh
# fails the build if it carries GPU code, names a GPU runtime or has a symbol the real module and its runtime do not
# define
function(korat_trunk_program t)
  if(WIN32)
    # delay-loaded: core/os.cpp loads the module from KORAT_GPU_MODULE before the first call into it. The manifest
    # (CMake merges it into the one it embeds) runs the program with the UTF-8 code page: paths are UTF-8 everywhere
    # in the engine
    target_sources(${t} PRIVATE ${CMAKE_SOURCE_DIR}/cmake/korat.manifest)
    # HIP functions come from korat-gpu.dll's forwarders, never from the HIP SDK's import library
    target_link_options(${t} PRIVATE "LINKER:/DELAYLOAD:korat-gpu.dll" "LINKER:/NODEFAULTLIB:amdhip64.lib")
    target_link_libraries(${t} PRIVATE delayimp)
    add_custom_command(TARGET ${t} POST_BUILD COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/cmake/check_trunk.py
                       ${LLVM_BIN} $<TARGET_FILE:${t}> VERBATIM)
  else()
    target_link_options(${t} PRIVATE -no-hip-rt)
    add_custom_command(TARGET ${t} POST_BUILD COMMAND ${CMAKE_SOURCE_DIR}/cmake/check_trunk.sh $<TARGET_FILE:${t}> VERBATIM)
  endif()
endfunction()

if(EXISTS ${CMAKE_SOURCE_DIR}/src/main.cpp)
  set_source_files_properties(${CMAKE_SOURCE_DIR}/src/main.cpp PROPERTIES COMPILE_FLAGS "${TRUNK_FLAGS}")
  add_executable(korat-engine ${CMAKE_SOURCE_DIR}/src/main.cpp)
  target_link_libraries(korat-engine PRIVATE korat_core)
  korat_trunk_program(korat-engine)
  install(TARGETS korat-engine RUNTIME DESTINATION bin)
endif()

# LLM engine (src/llm): its own library + korat-llm; cpu.cpp holds the AVX-512 expert kernels
file(GLOB LLM_SOURCES ${CMAKE_SOURCE_DIR}/src/llm/*.cpp)
list(REMOVE_ITEM LLM_SOURCES ${CMAKE_SOURCE_DIR}/src/llm/main.cpp ${CMAKE_SOURCE_DIR}/src/llm/convert.cpp)
set_source_files_properties(${LLM_SOURCES} PROPERTIES COMPILE_FLAGS "${TRUNK_FLAGS}")
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/llm/cpu.cpp PROPERTIES COMPILE_FLAGS
  "${TRUNK_FLAGS} -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512bf16 -mavx512vnni -mfma")
add_library(korat_llm STATIC ${LLM_SOURCES})
target_include_directories(korat_llm PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(korat_llm PUBLIC korat_core)
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/llm/main.cpp PROPERTIES COMPILE_FLAGS "${TRUNK_FLAGS}")
add_executable(korat-llm ${CMAKE_SOURCE_DIR}/src/llm/main.cpp)
target_link_libraries(korat-llm PRIVATE korat_llm)
korat_trunk_program(korat-llm)
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/llm/convert.cpp PROPERTIES COMPILE_FLAGS "${TRUNK_FLAGS}")
add_executable(korat-llm-convert ${CMAKE_SOURCE_DIR}/src/llm/convert.cpp)
target_link_libraries(korat-llm-convert PRIVATE korat_llm)
korat_trunk_program(korat-llm-convert)

# DeepSeek-V4.1 engine (src/ds4): korat-ds4
file(GLOB DS4_SOURCES ${CMAKE_SOURCE_DIR}/src/ds4/*.cpp)
list(REMOVE_ITEM DS4_SOURCES ${CMAKE_SOURCE_DIR}/src/ds4/main.cpp)
set_source_files_properties(${DS4_SOURCES} ${CMAKE_SOURCE_DIR}/src/ds4/main.cpp PROPERTIES COMPILE_FLAGS "${TRUNK_FLAGS}")
add_library(korat_ds4 STATIC ${DS4_SOURCES})
target_include_directories(korat_ds4 PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(korat_ds4 PUBLIC korat_core)
add_executable(korat-ds4 ${CMAKE_SOURCE_DIR}/src/ds4/main.cpp)
target_link_libraries(korat-ds4 PRIVATE korat_ds4)
korat_trunk_program(korat-ds4)

file(GLOB TOOL_SOURCES ${CMAKE_SOURCE_DIR}/tools/*.cpp)
foreach(src ${TOOL_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  set_source_files_properties(${src} PROPERTIES COMPILE_FLAGS "${TRUNK_FLAGS}")
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE korat_core)
  korat_trunk_program(${name})
endforeach()

# test_kernels has kernels of its own (references): a GPU program of its own, linked with the HIP runtime as usual
# (Linux only: on Windows it would need the module's functions without the module's DLL boundary)
if(NOT WIN32)
set_source_files_properties(${CMAKE_SOURCE_DIR}/tests/test_kernels.cpp PROPERTIES COMPILE_FLAGS "${HOST_FLAGS}")
add_executable(test_kernels ${CMAKE_SOURCE_DIR}/tests/test_kernels.cpp)
target_link_libraries(test_kernels PRIVATE korat_runtime)

# the plans' GPU branches vs the launch choices the engine made before (pre-split logic, former card table; no GPU)
set_source_files_properties(${CMAKE_SOURCE_DIR}/tests/test_tune.cpp PROPERTIES COMPILE_FLAGS "${HOST_FLAGS}")
add_executable(test_tune ${CMAKE_SOURCE_DIR}/tests/test_tune.cpp)
target_link_libraries(test_tune PRIVATE korat_sched korat_device korat_common)
endif()
