# Cross-building the Windows backend on Linux (scripts/build_win_cross.sh): the compiler is the Linux build's own
# (clang 21 with the HIP headers and device libraries it finds there), so the module's GPU code objects are those of the
# Linux module; the MSVC / Windows SDK headers and libraries, the Visual C++ runtime and the Windows HIP runtime come
# from a sysroot made by scripts/win_sysroot.py.
#   cmake -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/win-cross.cmake -DWIN_SYSROOT=<sysroot> [-DLLVM_BIN=<clang's bin>] ...
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)
set(LLVM_BIN "/usr/lib/llvm-21/bin" CACHE PATH "the Linux build's clang")
set(WIN_SYSROOT "$ENV{WIN_SYSROOT}" CACHE PATH "scripts/win_sysroot.py output")
if(NOT EXISTS "${WIN_SYSROOT}/VC/Tools/MSVC")
  message(FATAL_ERROR "WIN_SYSROOT (${WIN_SYSROOT}): no Windows sysroot there (scripts/win_sysroot.py makes one)")
endif()
# (try_compile projects see these too)
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES LLVM_BIN WIN_SYSROOT)
set(CMAKE_CXX_COMPILER "${LLVM_BIN}/clang++")
set(CMAKE_CXX_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_LINKER "${LLVM_BIN}/lld-link")
# (the GNU-style clang driver: CMake archives with ar-style commands; llvm-ar writes COFF archives)
set(CMAKE_AR "${LLVM_BIN}/llvm-ar")
set(CMAKE_RANLIB "${LLVM_BIN}/llvm-ranlib")
set(CMAKE_RC_COMPILER "${LLVM_BIN}/llvm-rc")
set(CMAKE_MT "${LLVM_BIN}/llvm-mt")
set(CMAKE_CXX_FLAGS_INIT "-Xmicrosoft-windows-sys-root \"${WIN_SYSROOT}\"")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Xmicrosoft-windows-sys-root \"${WIN_SYSROOT}\"")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-Xmicrosoft-windows-sys-root \"${WIN_SYSROOT}\"")
set(CMAKE_FIND_ROOT_PATH "${WIN_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
