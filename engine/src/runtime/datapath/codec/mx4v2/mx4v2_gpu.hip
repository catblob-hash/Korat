// mx4v2_gpu: GPU decoder for .mx4v2 expert blobs (RAW codes+scales / BF16 / fused GEMV). See mx4v2_gpu.h (API) and
// mx4v2.h (format). Build: hipcc -x hip --offload-arch=gfx1201 -O3 -c mx4v2_gpu.hip
//
// Kernel structure: persistent workgroups of 16 waves. Work = chunks (32 rows x one column segment of one matrix;
// lane = row), ordered longest first (w1/w3 chunks: 32 blocks, then w2 chunks: 24 blocks). GEMV tasks are row groups
// instead (the wave decodes the row's segments in order, so the fp32 sums keep the row order). A workgroup takes a group of 16 consecutive
// chunks from an atomic counter (one chunk per wave), with the magnitude/side tables of all needed matrices of the
// chunks' layer resident in LDS (reloaded only when the layer changes).
// Per wave LDS: a 512-word ring of the chunk's rANS word stream (+32 mirrored words), refilled 128 words at a time at
// block starts and half blocks; GEMV adds the activation block (fp32) of the wave's current 32 columns.
// This file: the decoder (RAW / BF16) and the host API. The fused GEMV mode is instantiated in arch/mx4v2_gemv.hip.
#include "mx4v2_dec.inc"

// ==================================================================================================================
// host API
Mx4v2Models::Mx4v2Models() {
  for (auto& v : slot_of_layer) v = -1;
}
Mx4v2Models::~Mx4v2Models() {
  for (auto& p : d_img) if (p) (void)hipFree(p);
  if (d_slot_of_layer) (void)hipFree(d_slot_of_layer);
  if (d_ctl) (void)hipFree(d_ctl);
}

bool mx4v2_parse_head(const void* buf, size_t len, Mx4v2Head* out, std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  if (len < sizeof(FileHdr)) return fail("short head");
  memcpy(&out->fh, buf, sizeof(FileHdr));
  const FileHdr& fh = out->fh;
  if (memcmp(fh.magic, "MX4V2", 5)) return fail("bad magic");
  if (fh.version != kVersion) return fail("mx4v2 file version 1 (whole-row chunks): re-encode it (column segments)");
  if (fh.pb != 8) return fail("file encoded with pb != 8 (the GPU decoder needs --pb 8)");
  if (fh.nmodels == 0 || fh.nmodels > 3 * MX4V2_MAX_LAYERS || fh.nexperts > (1u << 24)) return fail("bad counts");
  if (fh.models_off + (uint64_t)fh.nmodels * sizeof(ModelV2) > len) return fail("models outside buffer");
  if (fh.dir_off + (uint64_t)fh.nexperts * sizeof(ExpertDir) > len) return fail("dir outside buffer");
  out->models.resize(fh.nmodels);
  out->dir.resize(fh.nexperts);
  memcpy(out->models.data(), (const uint8_t*)buf + fh.models_off, fh.nmodels * sizeof(ModelV2));
  memcpy(out->dir.data(), (const uint8_t*)buf + fh.dir_off, fh.nexperts * sizeof(ExpertDir));
  for (const ModelV2& m : out->models) {
    if (m.kind > 2 || m.layer >= MX4V2_MAX_LAYERS) return fail("bad model layer/kind");
    for (int c = 0; c < kNMagCtx; c++) {
      uint32_t s = 0;
      for (int k = 0; k < 8; k++) s += m.mag_freq[c][k];
      if (s != 256) return fail("magnitude frequencies do not sum to 256");
    }
    for (int c = 0; c < kNSideCtx; c++) {
      uint32_t s = 0;
      for (int k = 0; k < kNSide; k++) s += m.side_freq[c][k];
      if (s != 4096) return fail("side frequencies do not sum to 4096");
    }
  }
  for (const ExpertDir& d : out->dir)
    if (d.off % kAlign || d.bytes % kAlign || d.off + d.bytes > fh.file_size) return fail("bad expert dir entry");
  return true;
}

#ifndef _WIN32  // POSIX file I/O (the engine reads heads with its own: datapath::read_mx4v2_head)
bool mx4v2_read_head(int fd, Mx4v2Head* out, std::string* err) {  // aligned buffers: works on O_DIRECT fds too
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  void* p = nullptr;
  if (posix_memalign(&p, kAlign, kAlign)) return fail("alloc");
  std::unique_ptr<void, void (*)(void*)> g1(p, free);
  if (pread(fd, p, kAlign, 0) != (ssize_t)kAlign) return fail("read");
  FileHdr fh;
  memcpy(&fh, p, sizeof fh);
  if (memcmp(fh.magic, "MX4V2", 5) || fh.blobs_off > (1ull << 30) || fh.blobs_off % kAlign) return fail("bad magic");
  void* q = nullptr;
  if (posix_memalign(&q, kAlign, fh.blobs_off)) return fail("alloc");
  std::unique_ptr<void, void (*)(void*)> g2(q, free);
  if (pread(fd, q, fh.blobs_off, 0) != (ssize_t)fh.blobs_off) return fail("read head");
  return mx4v2_parse_head(q, fh.blobs_off, out, err);
}
#endif

bool mx4v2_check_blob(const void* blob, size_t bytes, std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  if (bytes < sizeof(ExpertHdr)) return fail("short blob");
  ExpertHdr h;
  memcpy(&h, blob, sizeof h);
  if (memcmp(h.magic, "MX4E", 4)) return fail("bad blob magic");
  uint32_t ch = 0;
  for (int j = 0; j < 3; j++) {
    if (!shape_ok(h.mat[j], j)) return fail("unexpected matrix shape / order / segments");
    ch += h.mat[j].nchunks;
  }
  if (h.nchunks != ch || sizeof(ExpertHdr) + 4 * (size_t)(ch + 1) > bytes) return fail("bad chunk count");
  const uint32_t* off = (const uint32_t*)((const uint8_t*)blob + sizeof(ExpertHdr));
  for (uint32_t c = 0; c < ch; c++)
    if (off[c] % 16 || off[c] >= off[c + 1] || off[c + 1] > bytes) return fail("bad chunk offsets");
  return true;
}

hipError_t mx4v2_models_add(Mx4v2Models& M, const Mx4v2Head& head) {
  if (head.fh.pb != 8) return hipErrorInvalidValue;
  for (const ModelV2& md : head.models) {
    if (md.layer >= MX4V2_MAX_LAYERS || md.kind > 2) return hipErrorInvalidValue;
    int& sl = M.slot_of_layer[md.layer];
    if (sl < 0) {
      sl = M.nslots++;
      ModelV2 z{};
      M.host.resize((size_t)M.nslots * 3, z);
    }
    M.host[(size_t)sl * 3 + md.kind] = md;
  }
  hipError_t e;
  if (!M.grid_wgp) {
    int dev = 0;
    hipDeviceProp_t prop;
    if ((e = hipGetDevice(&dev)) != hipSuccess || (e = hipGetDeviceProperties(&prop, dev)) != hipSuccess) return e;
    M.grid_wgp = prop.multiProcessorCount;
  }
  if (!M.d_ctl) {
    if ((e = hipMalloc(&M.d_ctl, (2 * kPool + 16) * 4)) != hipSuccess) return e;
    if ((e = hipMemset(M.d_ctl, 0, (2 * kPool + 16) * 4)) != hipSuccess) return e;
  }
  if (!M.d_slot_of_layer && (e = hipMalloc(&M.d_slot_of_layer, sizeof(M.slot_of_layer))) != hipSuccess) return e;
  if ((e = hipMemcpy(M.d_slot_of_layer, M.slot_of_layer, sizeof(M.slot_of_layer), hipMemcpyHostToDevice)) != hipSuccess) return e;
  std::vector<uint8_t> img((size_t)M.nslots * 3 * kImgBytes);
  for (int mode = 0; mode < 3; mode++) {
    for (size_t i = 0; i < (size_t)M.nslots * 3; i++) build_img(M.host[i], mode, img.data() + i * kImgBytes);
    if (M.d_img[mode]) (void)hipFree(M.d_img[mode]);
    M.d_img[mode] = nullptr;
    if ((e = hipMalloc(&M.d_img[mode], img.size())) != hipSuccess) return e;
    if ((e = hipMemcpy(M.d_img[mode], img.data(), img.size(), hipMemcpyHostToDevice)) != hipSuccess) return e;
  }
  return hipSuccess;
}

uint32_t mx4v2_get_error(const Mx4v2Models& M) {
  uint32_t v = 0;
  if (M.d_ctl && hipMemcpy(&v, M.d_ctl + 2 * kPool, 4, hipMemcpyDeviceToHost) != hipSuccess) return ~0u;
  return v;
}
void mx4v2_clear_error(const Mx4v2Models& M) {
  if (M.d_ctl) (void)hipMemset(M.d_ctl + 2 * kPool, 0, 4);
}

hipError_t mx4v2_decode_raw(const Mx4v2Job* jobs, int n, const Mx4v2Models& m, hipStream_t st) {
  return launch<MODE_RAW, 0, P_ALL>(jobs, n, 0, m, st);
}
hipError_t mx4v2_decode_raw_part(const Mx4v2Job* jobs, int n, int part, const Mx4v2Models& m, hipStream_t st) {
  return part == MX4V2_W13 ? launch<MODE_RAW, 0, P_W13>(jobs, n, 0, m, st) : launch<MODE_RAW, 0, P_W2>(jobs, n, 0, m, st);
}
hipError_t mx4v2_decode_bf16(const Mx4v2Job* jobs, int n, const Mx4v2Models& m, hipStream_t st) {
  return launch<MODE_BF16, 0, P_ALL>(jobs, n, 0, m, st);
}
