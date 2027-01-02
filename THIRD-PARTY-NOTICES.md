# Third-party notices

Korat's service is distributed under the Elastic License 2.0 ([`LICENSE`](LICENSE)), the desktop app under GPL-3.0-or-later ([`app/LICENSE`](app/LICENSE)); see [`LICENSING.md`](LICENSING.md). The notices below are for the
code and data in this tree that others wrote, and for what the release packages carry besides Korat's own programs. The Rust crates the
service and the desktop app link are listed, with their license texts, in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md). These two files and the license ship in every package: the service and every kernel library (Linux and
Windows), the macOS app (`Korat.app/Contents/Resources`) and the Windows app's folder.

What each package carries:

| Package | Korat's own | Third-party, see below |
|---|---|---|
| `korat-service-<v>-linux-<arch>.tar.gz` (service) | `korat-serve`, `korat-engine`, `korat-llm` | nlohmann/json, ggml tables (in `korat-engine`); `lib/`: libstdc++, libgcc_s; `data/`: tokenizers |
| `korat-<id>-<v>-linux-<arch>.tar.gz` (kernel library) | `lib/libkorat-gpu.so` | `lib/`: the HIP runtime and what it loads (HIP, HSA, comgr, LLVM, libdrm, ...) |
| `korat-blackwell-<v>-linux-<arch>.tar.gz` (kernel library for NVIDIA cards) | `lib/libkorat-gpu.so`, `lib/korat-sass.bin` | in them: functions of NVIDIA's libdevice and what NVIDIA's `ptxas` wrote; AMD's sine (ROCm-Device-Libs); HIP's names |
| `korat-service-<v>-windows-<arch>.zip` (service) | `korat-serve.exe`, `korat-engine.exe`, `korat-llm.exe` | nlohmann/json, ggml tables; the Visual C++ runtime DLLs; `data\`: tokenizers |
| `korat-<id>-<v>-windows-<arch>.zip` (kernel library) | `lib\korat-gpu.dll` | `lib\`: the HIP runtime for Windows (amdhip64, amd_comgr, rocm_kpack) |
| `Korat-<v>-macos-<arch>.dmg`, `Korat-<v>-windows-<arch>-setup.exe` (app) | `korat` | Lucide icons; the Rust crates of THIRD-PARTY-LICENSES.md |
| `korat-web-<v>-linux-<arch>.tar.gz` (in a browser) | `korat-web`, `page/korat.wasm`, `page/*.js` | Lucide icons; `page/fonts/`: Inter, Noto Sans Mono, Noto Sans CJK SC, cut down; the Rust crates of THIRD-PARTY-LICENSES.md |

On Linux the libraries a package bundles are copied from the Ubuntu packages of the build machine, unmodified. Each package's `licenses/`
folder holds the Debian `copyright` file of every package a bundled library came from (its authors and full license texts) and
`SOURCES.txt`, which names each library's source package and version; their source is at `https://launchpad.net/ubuntu/+source/<source
package>/<version>` (the libraries under the LGPL among them, libnuma and libelf, can be replaced: they are separate files loaded at run
time).

---

## nlohmann/json — MIT

**In:** `korat-engine` (header-only, compiled in). <https://github.com/nlohmann/json>

```text
MIT License

Copyright (c) 2013-2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## ggml quantisation tables — MIT

**In:** `engine/src/core/ggml_tables.inc` (grids, sign patterns and code books of the GGUF quantisation types, verbatim from
`ggml/src/ggml-common.h` of [llama.cpp](https://github.com/ggml-org/llama.cpp)) and the unpacking of these types in `engine/src/core/gguf.cpp` (after `ggml/src/ggml-quants.c`), compiled into `korat-engine` and the kernel libraries; `backend/src/nemochonk.jinja` and `plugins/official/language-models/src/nemochonk.jinja` (the chat template of
NemoChonk, verbatim from its `models/templates/mistralai-NemoChonk.jinja`) and the rules by which a GGUF file's vocabulary cuts a text and ends a reply (`backend/src/gguf_lm.rs`, `plugins/official/language-models/src/vocab.rs`, after `src/llama-vocab.cpp`),
compiled into `korat-serve`.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## HIP runtime (ROCm CLR) — MIT; ROCr, comgr, LLVM — NCSA / Apache-2.0 WITH LLVM-exception

**In:** the `lib/` of the kernel libraries for AMD cards. Such a library carries the HIP runtime its kernels were built against, so a machine needs nothing but its
GPU driver. The module for NVIDIA cards has nothing of the runtime; the names and numbers of HIP's interface that its own functions answer to
(`engine/src/nv/include/hip/hip_runtime.h`, `engine/src/nv/hip_api.cpp`) are HIP's, MIT (the text below).

- Linux: `libamdhip64` (ROCm CLR), `libhsa-runtime64` and `libhsakmt` (ROCr), `libamd_comgr` (comgr), `libLLVM` (LLVM), and the system
  libraries they load (libdrm, libdrm_amdgpu, libelf, libnuma, libffi, libedit, libbsd, libmd, libtinfo, libxml2, libz, libzstd). Their
  license texts are the Debian `copyright` files in the module's `licenses/`.
- Windows: `amdhip64_7.dll` (ROCm CLR) and `rocm_kpack.dll` from AMD's TheRock build of ROCm, MIT (the text below); `amd_comgr.dll`,
  Apache-2.0 WITH LLVM-exception, whose `LICENSE.txt` is in the module's `licenses\`.

```text
MIT License

Copyright (c) 2008-2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

---

## ROCm-Device-Libs — University of Illinois / NCSA

**In:** all kernel libraries: the reduction and the polynomials of the sine and cosine, after `ocml` of
[ROCm-Device-Libs](https://github.com/ROCm/llvm-project/tree/amd-staging/amd/device-libs).

```text
==============================================================================
ROCm-Device-Libs Release License
==============================================================================
University of Illinois/NCSA
Open Source License

Copyright (c) 2014-2016, Advanced Micro Devices, Inc.
All rights reserved.

Developed by:

    AMD Research and AMD HSA Software Development

    Advanced Micro Devices, Inc.

    www.amd.com

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal with
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimers.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimers in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of the LLVM Team, University of Illinois at
      Urbana-Champaign, nor the names of its contributors may be used to
      endorse or promote products derived from this Software without specific
      prior written permission.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE
SOFTWARE.
```

---

## NVIDIA CUDA Toolkit (kernel library for NVIDIA cards)

**In:** `libkorat-gpu.so` of the module `blackwell`, as object code: functions of the Common Device Math Functions Library (`libdevice`) of the NVIDIA CUDA Toolkit 12.9 and small inline functions
of its headers. The compiled kernels in it were assembled by NVIDIA's `ptxas`; `korat-sass.bin` holds Korat's own machine code in files of the form `ptxas` gives them. No library of the CUDA Toolkit
and no file of the driver is in the package; this tree holds none of NVIDIA's texts.

This software contains components of the NVIDIA CUDA Toolkit, © NVIDIA Corporation & affiliates, all rights reserved, distributed under the
[NVIDIA CUDA Toolkit End User License Agreement](https://docs.nvidia.com/cuda/eula/), Attachment A. Korat's license does not cover them. They may be used on systems with NVIDIA GPUs only, and only as a part of this
program; they may not be taken out of it, reverse engineered, decompiled or disassembled. Korat is neither sponsored nor endorsed by NVIDIA. NVIDIA and CUDA are trademarks of NVIDIA Corporation.

```text
NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
OF THESE LICENSED DELIVERABLES.

U.S. Government End Users.  These Licensed Deliverables are a
"commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
1995), consisting of "commercial computer software" and "commercial
computer software documentation" as such terms are used in 48
C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
U.S. Government End Users acquire the Licensed Deliverables with
only those rights set forth herein.
```

---

## GCC runtime libraries (Linux trunk) — GPL-3.0 WITH GCC-exception-3.1

**In:** the Linux trunk's `lib/`: `libstdc++.so.6` and `libgcc_s.so.1`, the C++ runtime of `korat-engine` and the HIP runtime, copied
from the Ubuntu packages `libstdc++6` and `libgcc-s1`. They are under the GNU GPL version 3 with the GCC Runtime Library Exception 3.1;
the texts are in the trunk's `licenses/` (the packages' Debian `copyright` files).

---

## Microsoft Visual C++ runtime (Windows trunk and app)

**In:** the Windows trunk: `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, unmodified, from the Visual C++ Redistributable of
Visual Studio 2022. The Windows app (`korat.exe`) has the static C runtime of the same (`libcmt`, `libvcruntime`, the static Universal C
runtime) linked in instead. They are Microsoft's, Copyright (C) Microsoft Corporation, distributed as "Distributable Code" under the
Microsoft Software License Terms of Visual Studio, and are not covered by Korat's license.

---

## Tokenizers — Apache-2.0

**In:** the service packages' `data/`, each from a repository under Apache-2.0:

- `qwen3vl_tokenizer.json`: the tokenizer of [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (`tokenizer.json`), which Qwen3-VL and Qwen-Image work with too,
  Copyright 2024 Alibaba Cloud, unmodified.
- `qwen35_tokenizer.json`: the Qwen3.5 tokenizer (Copyright 2026 Alibaba Cloud) as published with MOSS-Image (Copyright the OpenMOSS authors), from
  [unsloth/MOSS-Image-SFT-FP8](https://huggingface.co/unsloth/MOSS-Image-SFT-FP8) (`tokenizer/tokenizer.json`), unmodified.
- `t5_tokenizer.json`: the vocabulary of Google's [T5](https://huggingface.co/google-t5/t5-base), from [Flex.1-alpha](https://huggingface.co/ostris/Flex.1-alpha)
  (`tokenizer_2/tokenizer.json`), Copyright 2025 Ostris, LLC. Changed: `prepend_scheme` of its pre-tokenizer is "first" instead of "always", and the file is written without spaces and line breaks.
- `muse_tokenizer.json`: the tokenizer of [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`tokenizer.json`), Meta, unmodified. Its chat template
  (`chat_template.jinja` there, `backend/src/muse.jinja` and `plugins/official/language-models/src/muse.jinja` here) is compiled into `korat-serve` and into the plugin of the language models.

The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## CLIP's merge list — MIT

`korat-serve` contains the list of byte pair merges of [OpenAI CLIP](https://github.com/openai/CLIP) (`backend/src/clip_merges.txt`),
unmodified. Copyright (c) 2021 OpenAI. The MIT text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## torchaudio — BSD-2-Clause

`korat-serve` contains the resampling filter and the measure of loudness of [torchaudio](https://github.com/pytorch/audio) (`plugins/official/speech/src/pcm.rs`), rewritten in Rust, `korat-engine` the filter in C++ (`engine/src/models/{codec1d_enc,s3_sound}.cpp`).

```text
BSD 2-Clause License

Copyright (c) 2017 Facebook Inc. (Soumith Chintala),
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## pydub — MIT

What counts as silence in a sound, and what is left when it is cut (`Cut` in `plugins/official/speech/src/pcm.rs`), follows `silence.py` of [pydub](https://github.com/jiaaro/pydub), Copyright (c) 2011 James Robert, http://jiaaro.com, rewritten in Rust.
The MIT text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## PyTorch, avx_mathfun — BSD-3-Clause, zlib

**In:** `korat-engine` and `korat-llm`, rewritten in C++ after [PyTorch](https://github.com/pytorch/pytorch) (ATen): `torch.randn` on a CPU, that is `normal_fill` (`engine/src/pipeline/torch_rng.h`, `engine/src/core/torch_rng.h`); the bicubic weights
of `interpolate` (`engine/src/pipeline/engine_ksr.cpp`, `engine/src/models/lllite.cpp`); pictures resized with weights of 16 bits (`resize_torch` in `engine/src/llm/pictures.cpp`). Logarithm, sine and cosine in `pipeline/torch_rng.h` are those of
avx_mathfun as PyTorch carries it (`aten/src/ATen/native/cpu/avx_mathfun.h`), an altered version: plain C++, one value at a time; the plugin `voxcpm` has the same in Rust (`plugins/official/voxcpm/src/random.rs`).

PyTorch (the part of its license that is about its own code, not Caffe2's):

```text
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

avx_mathfun:

```text
 AVX implementation of sin, cos, sincos, exp and log

 Based on "sse_mathfun.h", by Julien Pommier
 http://gruntthepeon.free.fr/ssemath/

 Copyright (C) 2012 Giovanni Garberoglio
 Interdisciplinary Laboratory for Computational Science (LISC)
 Fondazione Bruno Kessler and University of Trento
 via Sommarive, 18
 I-38123 Trento (Italy)

This software is provided 'as-is', without any express or implied
warranty.  In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not
   claim that you wrote the original software. If you use this software
   in a product, an acknowledgment in the product documentation would be
   appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be
   misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.

(this is the zlib license)
```

## Pillow, OpenCV — MIT-CMU, BSD-3-Clause

**In:** `korat-engine` and `korat-llm`, rewritten in C++: pictures made larger and smaller with the values these give.

- [Pillow](https://github.com/python-pillow/Pillow), `src/libImaging/Resample.c`: `resize_pil` in `engine/src/models/vit_image.cpp`; `engine/src/pipeline/lanczos.h`, by way of `dfr_helpers/lanczos.py` of LTX-2 (below); the weights in `engine/src/llm/pictures.cpp`, by way of PyTorch.
- [OpenCV](https://github.com/opencv/opencv), `modules/imgproc/src/resize.cpp`: the cubic weights and the samples they are for (`taps` and `cubic_weights` in `vit_image.cpp`, `resize_cv` in `llm/pictures.cpp`). OpenCV as a whole is under Apache-2.0; this file has a license of its own at its head.

Pillow:

```text
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```

OpenCV's `resize.cpp`:

```text
License Agreement
For Open Source Computer Vision Library

Copyright (C) 2000-2008, 2017, Intel Corporation, all rights reserved.
Copyright (C) 2009, Willow Garage Inc., all rights reserved.
Copyright (C) 2014-2015, Itseez Inc., all rights reserved.
Third party copyrights are property of their respective owners.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

  * Redistribution's of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.

  * Redistribution's in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

  * The name of the copyright holders may not be used to endorse or promote products
    derived from this software without specific prior written permission.

This software is provided by the copyright holders and contributors "as is" and
any express or implied warranties, including, but not limited to, the implied
warranties of merchantability and fitness for a particular purpose are disclaimed.
In no event shall the Intel Corporation or contributors be liable for any direct,
indirect, incidental, special, exemplary, or consequential damages
(including, but not limited to, procurement of substitute goods or services;
loss of use, data, or profits; or business interruption) however caused
and on any theory of liability, whether in contract, strict liability,
or tort (including negligence or otherwise) arising in any way out of
the use of this software, even if advised of the possibility of such damage.
```

## Blur, pyramids, Lab — MIT, Apache-2.0

- The widths of the three boxes a Gaussian blur is made of (`gaussian` in `backend/src/images.rs`) are worked out as in Ivan Kutskir's [Fastest Gaussian blur](https://blog.ivank.net/fastest-gaussian-blur.html), © 2010 - 2026 Ivan Kutskir, whose code is under the MIT license by the page's own word. The MIT text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).
- [kornia](https://github.com/kornia/kornia), Copyright 2018 Kornia Team, Apache-2.0: the steps of the pyramids in `backend/src/blend.rs` (`geometry/transform/pyramid.py`) and sRGB <-> Lab in `engine/src/pipeline/scail.h` (`color/lab.py`, `color/xyz.py`), rewritten in Rust and C++.

## ACE-Step 1.5 — MIT

`engine/src/llm/plan_grammar.cpp` is rewritten after the constrained decoding of [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) (copyright (c) 2026 ACEStep).

## Networks the engine's kernels were written after

Some kernels in `engine/src/arch` compute operators as the code of these projects does: [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) and [BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2)
(copyright (c) Peng Zheng, MIT), [Swin Transformer](https://github.com/microsoft/Swin-Transformer) (copyright (c) Microsoft, MIT), [BEN3](https://github.com/PramaLLC/BEN3) (Prama LLC, MIT),
[FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus) (Shanghai AI Laboratory and others, Apache-2.0), [SeedVR](https://github.com/ByteDance-Seed/SeedVR) (Copyright (c) 2025 Bytedance Ltd. and / or
its affiliates, Apache-2.0), [LongCat-Video-Avatar](https://github.com/meituan-longcat/LongCat-Video) (copyright (c) 2025 Meituan, MIT) and [Unlimited-OCR 2](https://huggingface.co/baidu/Unlimited-OCR-2) (Baidu, MIT).

The AMD geometry code (meshes out of grids, fewer faces) follows [CuMesh](https://github.com/JeffreyXiang/CuMesh) (Copyright (c) 2025 Jianfeng XIANG, MIT) and the flexible dual grid of [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (Copyright (c) Microsoft Corporation, MIT). `engine/src/runtime/datapath/codec/wz/tools/synth_quant.py`, in no package, has three lines of [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Copyright (c) 2025 Comfy Org, Apache-2.0).

## Models written after their makers' code — Apache-2.0, MIT

**In:** `korat-engine`, written anew in C++ (`engine/src/models`, `engine/src/pipeline`); what else is named, where it says so. No weights are included.

- [Diffusers](https://github.com/huggingface/diffusers), Copyright The HuggingFace Team and, by model, the Qwen-Image Team, the Alibaba Z-Image Team, the MiniMax Team, Apache-2.0: Qwen-Image 2.1 (`qwen_dit.*`), Z-Image (`zimage_dit.*`, `engine_zimage.cpp`), FLUX.2's VAE (`flux2_vae.*`),
  MiniMax H3 (`h3_dit.*`, `h3_vae.*`, `h3_audio_vae.*`, `h3_video_enc.*`, `engine_h3.cpp`, `engine_h3_film.cpp`).
- [Transformers](https://github.com/huggingface/transformers), Copyright 2018- The Hugging Face team, for the Higgs tokenizer also Boson AI, for Qwen3-VL The Qwen Team, Apache-2.0: umT5 (`umt5.*`), Qwen3-VL and Qwen3.5 (`qwen3vl.*`), the encoder of the Higgs audio tokenizer (`higgs_encoder.*`).
- [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun), Copyright (c) Alibaba, Inc. and its affiliates, Apache-2.0: the ControlNets of Z-Image and Qwen-Image 2.1 (`zimage_control.*`, `qwen_control.*`, `dit_controls.h`).
- [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec), Copyright (c) 2023-present, Descript, MIT: the convolutions and Snake units in `codec1d*`, `fish_codec*` and `higgs_encoder.*`.
- [TAESD](https://github.com/madebyollin/taesd), Copyright (c) 2023 Ollin Boer Bohan, MIT: the tiny autoencoder of FLUX.1's latents (`tiny_vae.*`).
- [sd-scripts](https://github.com/kohya-ss/sd-scripts), Copyright 2022 kohya-ss, Apache-2.0: names, metadata and places of Anima's ControlNet-LLLite (`lllite.*`, after `networks/control_net_lllite_anima.py`).
- [Kandinsky ImageSR](https://github.com/kandinskylab/kandinsky-image-sr), Copyright (c) 2026 kandinskylab, Copyright (c) 2026 gen-ai-team, MIT: network, tiles and the Flash path (`ksr_dit.*`, `engine_ksr.cpp`).
- [SnapRef](https://github.com/ArcAnima/SnapRef), ArcAnima, Apache-2.0: how its adapters for Anima and MOSS-Image read pictures (`controls.*`, `engine_anima.cpp`, `engine_moss.cpp`), and in `korat-serve`, in Rust, the rules of its Mix (`plugins/official/picture-and-video/src/snap_mix.rs`) and the sizes of its pictures (`backend/src/graph.rs`).
- [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image), OpenMOSS, Apache-2.0: in `korat-serve`, in Rust, how a layout is written for the model (`moss_layout_prompt` in `backend/src/jobs.rs`), after `skills/moss-image-prompt-enhancer/scripts/compile_prompt.py`.
- The inference code of [DeepSeek-V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`inference/`), Copyright (c) 2023 DeepSeek, MIT: kernels in the AMD library.

The Apache-2.0 and MIT texts are in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## MiniMax H3's references — Apache-2.0

**In:** `korat-serve`, rewritten in Rust. What MiniMax H3's references become before the network sees them, and how the prompt names them (`plugins/official/picture-and-video/src/h3.rs`; `plugins/official/picture-and-video/testdata/h3_given.py`): after
[Diffusers](https://github.com/huggingface/diffusers), the modular pipeline `minimax_h3`. Copyright The HuggingFace Team, Apache-2.0; the text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## MiniMax H3's further inputs and files — Apache-2.0, MIT

**In:** `korat-engine`, written anew in C++, and `korat-serve`.

- Its control networks (`engine/src/models/h3_control.*`) and the heads of parallel decoding, PDD (`plan_heads` in `h3_dit.cpp`): after [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun), copyright Alibaba PAI, Apache-2.0.
- Its latent upscalers (`h3_upscaler.*`): after [LBH-123-AI's node](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler), copyright (c) 2026 LBH-123-AI, MIT.
- A second time embedder and layers that are products of two (`h3_dit.*`): after [HyperFlow](https://github.com/Video-Rebirth/hyperflow) and [HyperFlow H3 Flash](https://github.com/Video-Rebirth/hyperflow-h3-flash),
  copyright 2026 The HyperFlow authors, Apache-2.0.
- The decoder of previews (`h3_tiny.*`): after [TAEHV](https://github.com/madebyollin/taehv), Copyright (c) 2025 Ollin Boer Bohan, MIT.

The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md). Where masks, windows and guides lie follows ComfyUI's behaviour; none of its code is here.

## LTX-2 — Apache-2.0

**In:** `korat-engine` and `korat-serve`, rewritten in C++ and Rust. How LTX's models are run, after [LTX-2](https://github.com/Lightricks/LTX-2) (`packages/ltx-core`, `packages/ltx-pipelines`), copyright Lightricks, Apache-2.0: guidance, the sampler with two
evaluations a step, noise, tiles and pieces of long videos (`engine/src/pipeline/{engine_ltx,engine_ltx_inputs,engine_ltx_render,engine_ltx_text,ltx_run,ltx_state,lanczos}.*`, `engine/src/models/ltx_*`), sizes, the round trip of given pictures through H.264
(`backend/src/{ltx,ltx_inputs}.rs`), high dynamic range (`hdr.rs`). The weights, which are not included, have the LTX-2 Community License.

## Ideogram 4.6, Krea 2, Cosmos-Predict2 — Apache-2.0 (code; the weights are not part of Korat)

**In:** `korat-engine` and `korat-serve`, written anew after the makers' code: [Ideogram 4.6](https://github.com/ideogram-oss/ideogram4.6) (`engine/src/models/ideogram_dit.*`, `engine/src/pipeline/engine_ideogram.cpp`; the check of captions, `plugins/official/picture-and-video/src/captions.rs`; how an edit gets the
pixels back that it did not change, `snapback.py`, in `backend/src/images.rs`), [Krea 2](https://github.com/krea-ai/krea-2) (`krea_dit.*`), and NVIDIA's [Cosmos-Predict2](https://github.com/nvidia-cosmos/cosmos-predict2), whose network Anima's is (`anima_dit.*`).

## Samplers and schedules — MIT, Apache-2.0

**In:** `korat-engine` (`engine/src/pipeline/{sampling,samplers_more,samplers_log}.*`). Most of them are the formulas of the papers named beside them. These follow programs:

- [k-diffusion](https://github.com/crowsonkb/k-diffusion), Copyright (c) 2022 Katherine Crowson, MIT: Heun's method, `dpm_2`, the `dpmpp` samplers, the Karras and exponential schedules.
- [ER-SDE-Solver](https://github.com/QinpengCui/ER-SDE-Solver), Copyright (c) 2023 Qinpeng Cui, MIT: `er_sde`. [SA-Solver](https://github.com/scxue/SA-Solver), Copyright (c) 2024 scxue, MIT: `sa_solver`, `sa_solver_pece`.
- [UniPC](https://github.com/wl-zhao/UniPC), Copyright (c) 2023 Wenliang Zhao, MIT, as [Wan](https://github.com/Wan-Video/Wan2.1) (Apache-2.0) runs it. The weights of `heunpp2` are those of [sd-webui-samplers-scheduler](https://github.com/Carzit/sd-webui-samplers-scheduler), Copyright (c) 2023 Carzit, MIT,
  those of `ipndm` [diff-sampler](https://github.com/zju-pi/diff-sampler)'s, Apache-2.0. The `linear_quadratic` schedule is Genmo's, from Mochi 1, Apache-2.0.

## Long videos in parts — Apache-2.0

**In:** `korat-engine`, written anew in C++. The windows and the noise they share (`engine/src/pipeline/scail.h`, `engine_h3_film.cpp`) are as in [ComfyUI-AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved), Copyright 2023 Jedrzej Kosinski, Apache-2.0.

`engine/src/pipeline/scail.h` (what corrects the drift of colours from one part to the next) and `engine_scail.cpp` (the driving video that runs backwards into its first frame) include code derived from
[ComfyUI-WanAnimatePlus](https://github.com/wuwukaka/ComfyUI-WanAnimatePlus), Copyright (c) 2026 wuwukasi/wuwukaka, Apache-2.0 (its `scail2_flow.py`, "auto_drift", and its transition video); changed in December 2026: rewritten in C++ for the engine's own latents and streaming. That known frames may
be held less firmly in the first steps (`"anchor"` in `engine_scail.cpp`) is an idea only, which its notice credits to others. Nobody named there endorses Korat. The notice, without its requirements of others and what it says of nodes that are not here:

```text
ComfyUI-WanAnimatePlus
Copyright (c) 2026 wuwukasi/wuwukaka

This project is an independently maintained fork / derivative project based on
kijai/ComfyUI-WanVideoWrapper:
https://github.com/kijai/ComfyUI-WanVideoWrapper

The original ComfyUI-WanVideoWrapper project and its original portions remain
copyrighted by kijai and its contributors. Other upstream or third-party
portions, including Alibaba Wan, ComfyUI, ComfyUI native quantization support,
and bundled model/feature implementations, remain copyrighted by their
respective authors. Deep thanks to those projects and contributors.

Additional SCAIL-2 two-phase sampling acknowledgement: the WanAnimatePlus
implementation was independently written, with thanks to
checknickname/ComfyUI-Scail2-Sampler-Helper for the two-phase sampling idea and
to user2318/ComfyUI-CustomNodeKit as an MIT-licensed reference project. This is
idea/reference credit and does not indicate incorporated source code from those
projects.

This project is distributed under the Apache License, Version 2.0. See LICENSE.

Modified portions and newly added source expression by wuwukasi/wuwukaka in
this repository are Copyright (c) 2026 wuwukasi/wuwukaka. Redistribution of this
project, derivative works, or modifications that include or are based on these
modified portions must retain this NOTICE and the copyright/modification notices
in the relevant source files.

[...]

The wuwukasi/wuwukaka additions/modifications include, without limitation:

[...]
- SCAIL-2 embeds and Flow support, including wrapper-native ref/pose/mask
  conditioning, official-compatible SCAIL-2 Flow embeds/sampler/VAE decode
  nodes for MODEL/VAE/CONDITIONING/LATENT/IMAGE workflow types, single-frame
  prefix reference handling, legacy prefix-mask pixel-frame handling,
  bg/prefix/reference ordering, prefix/transition freeze handling, decode-side
  canvas trimming, context-window prepend/fusion integration, loop tensor
  caching/background saves, loop colormatch/auto_drift correction, and
  two-phase freeze-mask sampling controls.
[...]
```

## Guesses of a language model, pictures and objects — MIT, Apache-2.0

- `engine/src/llm/dflash.*` is transcribed from [DFlash](https://github.com/z-lab/dflash), Copyright (c) 2026 Z Lab, MIT.
- How pictures and videos are made ready for Qwen's models (`backend/src/{sight,h3}.rs`), and the networks of SAM 3 with what follows an object through a clip (`engine/src/models/sam3*`), are written anew after [Transformers](https://github.com/huggingface/transformers), copyright The Hugging Face team, for SAM 3 also
  The Meta AI Authors, Apache-2.0; pictures for NemoChonk after [mistral-common](https://github.com/mistralai/mistral-common), Copyright 2024 Mistral AI, Apache-2.0. Where SAM 3.1 differs, it behaves as Meta's own program does. No weights are included; SAM 3's have the SAM License.
- The prompts of Fish Audio Drama 3 (`backend/src/speech_fish.rs`) have the forms [SGLang-Omni](https://github.com/sgl-project/sglang-omni) writes, Copyright 2025-2026 SGLang-Omni Team, Apache-2.0. The weights, not included, have the Fish Audio Community License, which has terms of its own for commercial and hosted use.
- Tokenizers made of a model's older files (`backend/src/{bpe,tekken,spm}.rs`, `from_pieces` in `ltx.rs`) and chat templates (`template.rs`, `jinja.rs`) follow Transformers' converters (`convert_slow_tokenizer.py`) and `apply_chat_template`, rewritten in Rust.
- [VoxCPM](https://github.com/OpenBMB/VoxCPM) (`engine/src/models/voxcpm*`, `backend/src/speech_vox.rs`, `plugins/official/voxcpm`), OpenBMB, and [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`qwen_tts*`, `speech_qwen.rs`), Alibaba Cloud, are written anew after their makers' code, Apache-2.0.

The Apache-2.0 and MIT texts are in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## YuE2, YuE2-VAE-RS, SheetSage2, librosa — Apache-2.0, MIT, CC BY-NC 4.0 (weights that are not part of Korat), ISC

The prompts, token layout and defaults of [YuE2](https://github.com/multimodal-art-projection/YuE) (Apache-2.0), its form of ABC and what its skill does with a score (`backend/src/song.rs`, `song/abc.rs`) are rewritten in Rust. How [SheetSage2](https://huggingface.co/m-a-p/SheetSage2)
is asked and which number means what is given by its weights (CC BY-NC 4.0); what turns its tokens into a score (`song/sheet.rs`) is a program of our own, written from a description of its results. `backend/src/testdata/song/score.abc` is the example of YuE's repository, unmodified. `song/hum.rs` follows the pYIN of [librosa](https://github.com/librosa/librosa) (ISC, Copyright (c) 2013--2023, librosa development team).

The halves of YuE2 that make its sound (`engine/src/models/yue2_{sound,vae,file}.*`) are written anew in C++ after the same repository. Its VAE is derived from [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools), Copyright (c) 2023 Stability AI, MIT, with the SnakeBeta of
[BigVGAN](https://github.com/NVIDIA/BigVGAN), Copyright (c) 2022 NVIDIA CORPORATION, MIT. The larger decoders and the wider latent (`load`, `widen` in `yue2_vae.cpp`) are after `yue2_vae_rs.py` and `yue2_vae_rs256.py` of
[YuE2-VAE-RS](https://huggingface.co/goldhub/YuE2-VAE-RS-x3), by Ruach Studio and Viktor Zhuromskyy, Apache-2.0, rewritten in December 2026; no weights are included. Its notice:

```text
YuE2-VAE-RS integration code
Copyright 2026 Viktor Zhuromskyy, Ruach Studio
https://github.com/igrbible/Ruach_Studio

This product includes software developed by Ruach Studio and Viktor Zhuromskyy:
yue2_vae_rs.py, yue2_vae_rs256.py (the 256 chain, U1 and D256), vae_rs_gguf.py, verify.py, the ComfyUI node pack comfyui-yue2-vae-rs, comfyui-native.patch and yue2_infer-pipeline.patch.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use these files except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

Attribution. Under section 4 (d) of the License, any redistribution of this code or of a work derived from it must include this NOTICE, and must credit "Ruach Studio and Viktor Zhuromskyy" in its NOTICE file, in its documentation, or where such third-party notices normally appear.

Third-party notices. The SnakeBeta activation and the Oobleck decoder layout follow stable-audio-tools (Stability AI, MIT License) and NVIDIA's BigVGAN (MIT License); their notices are shipped by m-a-p in YuE2-Vae/licenses/ and go along with this code.

The model weights are not covered by this NOTICE or by the Apache License. YuE2-VAE-RS-x3_v1, YuE2-VAE-RS-x3_v2 and the 256 chain, YuE2-VAE-RS-U1_v1 and YuE2-VAE-RS-D256_v1, are adaptations of m-a-p's YuE2-Vae and are licensed under CC BY-NC 4.0, as m-a-p's YuE2-3B and YuE2-Vae: non-commercial use; credit YuE2 and m-a-p, and Ruach Studio for VAE-RS.
```

The Apache-2.0 and MIT texts are in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## Kokoro, Chatterbox, ACE-Music V1 Flash — Apache-2.0, MIT (code; their weights are not part of Korat)

**In:** `korat-engine` and `korat-serve`, written anew after the makers' code: which layer follows which, the names in their files, constants, default settings, prompts.

- Kokoro (`engine/src/models/kokoro.*`, `backend/src/speech_kokoro.rs`): [kokoro](https://github.com/hexgrad/kokoro), hexgrad, Apache-2.0, whose network is after [StyleTTS 2](https://github.com/yl4579/StyleTTS2) (Copyright (c) 2023 Aaron (Yinghao) Li, MIT). Which of its voices OpenAI's names stand for is the table of [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI), Apache-2.0.
- Chatterbox (`engine/src/models/{chatter_t3,s3gen*,s3_sound}.*`, `backend/src/speech_chatter.rs`): [chatterbox](https://github.com/resemble-ai/chatterbox), Copyright (c) 2025 Resemble AI, MIT. Its sound half comes from [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) (Alibaba, Apache-2.0), [S3Tokenizer](https://github.com/xingchensong/S3Tokenizer) (Xingchen Song, Apache-2.0), [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) (Copyright (c) 2023 Shivam Mehta, MIT) and [3D-Speaker](https://github.com/modelscope/3D-Speaker) (Alibaba, Apache-2.0); its voice encoder from [Resemblyzer](https://github.com/resemble-ai/Resemblyzer) (Apache-2.0).
- ACE-Music V1 Flash (`engine/src/models/ace_flash_*`, `engine/src/llm/{loop,song,draft}.*`, `engine/src/pipeline/{engine_music_flash.cpp,flash_song.*}`, `backend/src/ace_flash.rs`): [ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash), Apache-2.0; `backend/src/loudness.rs` (the loudness of finished songs) is its `acemusic/audio_output.py` in Rust. `backend/src/ace_flash/yaml.rs` writes text as [PyYAML](https://github.com/yaml/pyyaml) does (Copyright (c) 2017-2021 Ingy döt Net, Copyright (c) 2006-2016 Kirill Simonov, MIT).
- Names and storage of the same models in other people's files (`engine/src/core/{gguf,onnx}.cpp`, `engine/src/models/kokoro.cpp`), read from their converters: llama.cpp's `conversion/kokoro.py` ([llama.cpp](https://github.com/ggml-org/llama.cpp), Copyright (c) 2023-2026 The ggml authors, MIT) and HOT-Step's Flash converters
  ([HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP), MIT; those files after ACE-Music's, Apache-2.0).

## Kokoro's text front end: misaki, PaddleSpeech, spaCy, jieba, pypinyin, zdic.net, Unihan, cn2an, pinyin-to-ipa, cutlet: Apache-2.0, MIT, CC0-1.0, Unicode-3.0

**In:** `korat-serve` (`plugins/official/phones/src/phones/`), rewritten in Rust, with their tables packed in `phones/data/` (`pack.py` names versions).

- [misaki](https://github.com/hexgrad/misaki) 0.9.4 and the splitting of [kokoro](https://github.com/hexgrad/kokoro), hexgrad, Apache-2.0: the English dictionaries and what is done with them; the letter-to-sound tables (`guess_*.bin`) are learned from these dictionaries. Its Chinese part is after [PaddleSpeech](https://github.com/PaddlePaddle/PaddleSpeech), Copyright (c) 2021 PaddlePaddle Authors, Apache-2.0.
- [spaCy](https://github.com/explosion/spaCy), the English tokenizer's rules: Copyright (C) 2016-2024 ExplosionAI GmbH, 2016 spaCy GmbH, 2015 Matthew Honnibal, MIT.
- [jieba](https://github.com/fxsjy/jieba) 0.42.1, dictionary and hidden Markov models: Copyright (c) 2013 Sun Junyi, MIT.
- [pypinyin](https://github.com/mozillazg/python-pinyin) 0.56.0: Copyright (c) 2016 mozillazg, 闲耘; [pypinyin-dict](https://github.com/mozillazg/pypinyin-dict) 0.9.0: Copyright (c) 2021 mozillazg, MIT. The readings in them are those of [phrase-pinyin-data](https://github.com/mozillazg/phrase-pinyin-data) 0.20.1 and 0.18.0: Copyright (c) 2017 mozillazg, and of [pinyin-data](https://github.com/mozillazg/pinyin-data) 0.16.2: Copyright (c) 2016 mozillazg, MIT.
- [zdic.net](https://www.zdic.net) (汉典), the readings in its dictionaries of words and of idioms, as phrase-pinyin-data has them (`zdic_cibs.txt`, `zdic_cybs.txt`), and of some single characters: given to the public domain by zdic.net under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- [Unihan Database](https://www.unicode.org/charts/unihan.html) of Unicode 18.0.0, the readings of single characters, as pinyin-data has them: Copyright © 1991-2026 Unicode, Inc., Unicode License v3.
- [cn2an](https://github.com/Ailln/cn2an) 0.5.24: Copyright (c) 2017 Ailln, MIT.
- [pinyin-to-ipa](https://github.com/stefantaubert/pinyin-to-ipa): Copyright (c) 2026 Stefan Taubert, [cutlet](https://github.com/polm/cutlet): Copyright (c) 2020 Paul O'Leary McCann, [Convert-Numbers-to-Japanese](https://github.com/Greatdane/Convert-Numbers-to-Japanese): Copyright (c) 2018 David Wilson, MIT.

The Apache-2.0, MIT and Unicode License v3 texts are in THIRD-PARTY-LICENSES.md.

## SCAIL-2 — Apache-2.0

**In:** `korat-engine` and `korat-serve`. The names SCAIL-2's own checkpoint and LoRAs have, and what stands for what in them (`engine/src/models/wan_names.h`), after the two conversion scripts of [SCAIL-2](https://github.com/zai-org/SCAIL-2), its default settings (`plugins/official/picture-and-video/src/scail.rs`), and how a video is cut into segments, its masks become planes and the job runs (`engine/src/pipeline/scail.h`, `engine_scail.cpp`, after `wan/scail.py` and `wan/utils/scail_utils.py`): Copyright 2026 Zhipu AI, Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0.

## Krea 2 Outpaint's two passes — Apache-2.0

**In:** `korat-serve`. How a canvas larger than its picture on both axes is made in two passes, and the seam (`plugins/official/picture-and-video/src/outpaint.rs`), after `outpaint.py` of [yijunwang2/krea2-outpaint](https://huggingface.co/yijunwang2/krea2-outpaint) (code Apache-2.0; the LoRA itself, which is not included, has the Krea 2 Community License), rewritten in Rust. The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## Krea 2's reference pictures — Apache-2.0

**In:** `korat-serve`, rewritten in Rust (`plugins/official/picture-and-video/src/krea_refs.rs`): how pictures are given to the LoRAs that read them. The LoRAs, not included, have licenses of their own.

- `encoded`, `seen`: after `pipeline.py` of [ostris/Krea2OstrisEdit](https://huggingface.co/ostris/Krea2OstrisEdit), Copyright 2026 Ostris, LLC, portions Copyright 2026 Krea AI and The HuggingFace Team.
- `fitted`, `grounded`, `Place`: after the nodes for conradlocke's Identity Edit, [lbouaraba/comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit).
- The forms of AnyPaint and ReID: after [yijunwang2/krea2-anypaint](https://huggingface.co/yijunwang2/krea2-anypaint) and [yijunwang2/krea2-reid](https://huggingface.co/yijunwang2/krea2-reid) (code Apache-2.0), whose pipeline is Ostris' (above), changed.

The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

---

## OmniVoice text rules — Apache-2.0

`korat-serve` contains the language list, the weights of letters for the length estimate and the voice attributes of
[OmniVoice](https://github.com/k2-fsa/OmniVoice) (`omnivoice/utils`), rewritten in Rust (`plugins/official/speech/src/speech_text.rs`,
`speech_langs.tsv`). The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

---

## Numbers written out for speech, ZipEnhancer — Apache-2.0

- `plugins/official/speech/src/spoken/` writes numbers, dates, money, units and signs of Chinese and English texts out after the rules and tables of
  [WeTextProcessing](https://github.com/wenet-e2e/WeTextProcessing) (`tn/chinese`, `tn/english`; copyright 2022 Zhendong Peng and others, Apache-2.0), rewritten in Rust; where it differs is said in the head of `mod.rs`.
- `engine/src/models/zipenhancer.*` and `plugins/official/voxcpm/src/denoise.rs` run ZipEnhancer as [ModelScope](https://github.com/modelscope/modelscope) has it (`models/audio/ans/zipenhancer*`, `pipelines/audio/ans_pipeline.py`; copyright Alibaba, Inc.
  and its affiliates, Apache-2.0), rewritten. No weights are included.

The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## Inter, Noto Sans Mono, Noto Sans CJK SC — SIL Open Font License 1.1

**In:** the page of `korat-web` (`page/fonts/`), each cut down to the characters the page may need and under the
same license. <https://github.com/rsms/inter>, <https://github.com/notofonts/latin-greek-cyrillic>, <https://github.com/notofonts/noto-cjk>

```text
Inter: Copyright 2016 The Inter Project Authors
Noto Sans Mono: Copyright 2015 Google LLC. All Rights Reserved.
Noto Sans CJK SC: (c) 2014-2021 Adobe (http://www.adobe.com/).

This Font Software is licensed under the SIL Open Font License, Version 1.1.

SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007

PREAMBLE

The goals of the Open Font License (OFL) are to stimulate worldwide development of collaborative
font projects, to support the font creation efforts of academic and linguistic communities, and to
provide a free and open framework in which fonts may be shared and improved in partnership with
others.

The OFL allows the licensed fonts to be used, studied, modified and redistributed freely as long as
they are not sold by themselves. The fonts, including any derivative works, can be bundled,
embedded, redistributed and/or sold with any software provided that any reserved names are not used
by derivative works. The fonts and derivatives, however, cannot be released under any other type of
license. The requirement for fonts to remain under this license does not apply to any document
created using the fonts or their derivatives.

DEFINITIONS

"Font Software" refers to the set of files released by the Copyright Holder(s) under this license
and clearly marked as such. This may include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the copyright statement(s).

"Original Version" refers to the collection of Font Software components as distributed by the
Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting, or substituting -- in part
or in whole -- any of the components of the Original Version, by changing formats or by porting the
Font Software to a new environment.

"Author" refers to any designer, engineer, programmer, technical writer or other person who
contributed to the Font Software.

PERMISSION & CONDITIONS

Permission is hereby granted, free of charge, to any person obtaining a copy of the Font Software,
to use, study, copy, merge, embed, modify, redistribute, and sell modified and unmodified copies of
the Font Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components, in Original or Modified Versions,
may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled, redistributed and/or sold with
any software, provided that each copy contains the above copyright notice and this license. These
can be included either as stand-alone text files, human-readable headers or in the appropriate
machine-readable metadata fields within text or binary files as long as those fields can be easily
viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font Name(s) unless explicit
written permission is granted by the corresponding Copyright Holder. This restriction only applies
to the primary font name as presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font Software shall not be used to
promote, endorse or advertise any Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written permission.

5) The Font Software, modified or unmodified, in part or in whole, must be distributed entirely
under this license, and must not be distributed under any other license. The requirement for fonts
to remain under this license does not apply to any document created using the Font Software.

TERMINATION

This license becomes null and void if any of the above conditions are not met.

DISCLAIMER

THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO ANY WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE COPYRIGHT
HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, INCLUDING ANY GENERAL, SPECIAL,
INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM OTHER DEALINGS IN THE
FONT SOFTWARE.
```

## ComfyUI — GPL-3.0

**In:** the desktop app and Korat in a browser; not in the backend's packages. Many of the canvas's nodes that need no model are those of [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (`nodes.py`, `comfy_extras`), ported to Rust
and changed since 2026-12-14: `app/src/graph/{more,expr,n_text,n_image,n_media}.rs` with the folders of the same names, `app/src/ops.rs`. `app/src/graph/arrange.rs` is after `arrange.ts` and
`selectionGridLayout.ts` of [ComfyUI's front end](https://github.com/Comfy-Org/ComfyUI_frontend). Copyright (C) the authors of ComfyUI, GPL-3.0; the text is in [`app/LICENSE`](app/LICENSE).

## Lucide icons — ISC

**In:** the desktop app (`korat`): the icons of its UI toolkit (`fluent`, `lucide.rs`) and `app/src/ui/widgets.rs`, SVG paths from
[Lucide](https://lucide.dev).

```text
ISC License

Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022.

Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

The portions from Feather:

```text
The MIT License (MIT)

Copyright (c) 2013-2017 Cole Bemis

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Steppe — MIT

The network and its samplers in `engine/src/models/steppe.*` are rewritten after [Steppe](https://github.com/TensorForger/ComfyUI-Steppe) (TensorForger, MIT).

