# Kernel library

`korat-engine kernels` reports the current card, the plan ABI, the native library ABI and available operations. The service uses this data to decide whether a plugin release is compatible.

The [C interface](../engine/src/kernels/kernels.h) exposes the versioned table through `korat_kernels(KORAT_KERNELS_ABI)`. Native callers check the returned pointer before using the operations. WebAssembly plugins use the [SDK](../plugins/sdk) to describe inputs and buffers and submit a checked plan. A plugin's `needs` field describes the plan ABI and required operation versions.

See [plugin development](plugins.md) and the [official plugin repositories](../README.md#plugins).
