#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#include <cuda_fp8.h>
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#include <cuda_fp4.h>
#endif
#endif

namespace d2c {

// IEEE FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mant, no Inf, NaN = 0x7F / 0xFF, max finite = 448.0).
// Bit-exact across all 254 finite E4M3FN values on Host, SM75, SM80, SM89, and SM120a!

inline float fp8_e4m3_to_f32_host(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t em = static_cast<uint32_t>(b) & 0x7Fu;
    if (em == 0x7Fu) return std::nanf("");
    if (em < 8u) {
        float mag = static_cast<float>(em) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    uint32_t bits = sign | ((em << 20) + 0x3C000000u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline uint8_t f32_to_fp8_e4m3_host(float f) {
    if (std::isnan(f)) return 0x7Fu;
    uint8_t sign = (f < 0.0f || std::signbit(f)) ? 0x80u : 0x00u;
    float a = std::fabs(f);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a < (1.0f / 1024.0f)) return sign; // Rounds to 0
    if (a < (1.0f / 64.0f)) {
        // Subnormal: multiples of 1/512, round-to-nearest-even
        float scaled = a * 512.0f;
        uint32_t q = static_cast<uint32_t>(std::nearbyintf(scaled));
        if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | (q & 0x7u));
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &a, sizeof(float));
    // Normal FP32 -> E4M3: exp_f32 in [121..135] -> exp_fp8 = exp_f32 - 120 in [1..15]
    uint32_t exp_m = bits - 0x3C000000u;
    // Round-to-nearest-even at bit 20
    uint32_t lsb = (exp_m >> 20) & 1u;
    exp_m += 0x7FFFFu + lsb;
    uint32_t em = exp_m >> 20;
    if (em > 0x7Eu) em = 0x7Eu;
    return static_cast<uint8_t>(sign | (em & 0x7Fu));
}

// IEEE FP4 E2M1 (1 sign, 2 exp bias 1, 1 mant) & OCP MXFP8 UE8M0 scale helpers (Stage Q2)
inline float fp4_e2m1_to_f32_host(uint8_t nib) {
    static constexpr float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kE2M1[nib & 0xFu];
}

inline float ue8m0_to_f32_host(uint8_t u8) {
    if (u8 == 0xFFu) return std::nanf("");
    if (u8 == 0u) return std::ldexp(1.0f, -127);
    uint32_t bits = static_cast<uint32_t>(u8) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

#if defined(__CUDACC__)

__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t em = static_cast<uint32_t>(b) & 0x7Fu;
    const float norm_val = __uint_as_float(sign | ((em << 20) + 0x3C000000u));
    const float sub_val = __uint_as_float(sign | __float_as_uint(static_cast<float>(em) * (1.0f / 512.0f)));
    return (em >= 8u) ? norm_val : sub_val;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_dev(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3));
#else
    uint32_t fb = __float_as_uint(f);
    uint8_t sign = static_cast<uint8_t>((fb >> 24) & 0x80u);
    float a = fabsf(f);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a < 0.0009765625f) return sign; // < 1/1024 -> 0
    if (a < 0.015625f) {                // < 2^-6 -> subnormal
        uint32_t q = static_cast<uint32_t>(rintf(a * 512.0f));
        return static_cast<uint8_t>(sign | (q >= 8u ? 8u : q));
    }
    uint32_t ab = __float_as_uint(a);
    uint32_t exp_m = ab - 0x3C000000u;
    uint32_t lsb = (exp_m >> 20) & 1u;
    exp_m += 0x7FFFFu + lsb;
    uint32_t em = exp_m >> 20;
    if (em > 0x7Eu) em = 0x7Eu;
    return static_cast<uint8_t>(sign | (em & 0x7Fu));
#endif
}

__device__ __forceinline__ void unpack_fp8x4_dev(uint32_t packed, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __nv_fp8x2_storage_t p0 = static_cast<__nv_fp8x2_storage_t>(packed & 0xFFFFu);
    __nv_fp8x2_storage_t p1 = static_cast<__nv_fp8x2_storage_t>((packed >> 16) & 0xFFFFu);
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
#else
    out[0] = fp8_e4m3_to_f32_dev(static_cast<uint8_t>(packed & 0xFFu));
    out[1] = fp8_e4m3_to_f32_dev(static_cast<uint8_t>((packed >> 8) & 0xFFu));
    out[2] = fp8_e4m3_to_f32_dev(static_cast<uint8_t>((packed >> 16) & 0xFFu));
    out[3] = fp8_e4m3_to_f32_dev(static_cast<uint8_t>((packed >> 24) & 0xFFu));
#endif
}

// Bit-exact zero-branch FP8x4 -> float[4] scaled by 2^-8 on SM<89 (1.0 on SM89+):
// ALL 254 finite IEEE E4M3FN encodings (zero, subnormals, normals, +/-) map EXACTLY to FP16 * 2^-8
// via 3 bitwise ops per pair — zero shared memory, zero bank conflicts, zero branches!
// Caller simply folds `kFp8FastUnpackScale` (256.0f on SM<89, 1.0f on SM89+) into its per-row/per-head scale!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ constexpr float kFp8FastUnpackScale = 1.0f;
#else
__device__ constexpr float kFp8FastUnpackScale = 256.0f;
#endif

__device__ __forceinline__ void unpack_fp8x4_fast_dev(uint32_t packed, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unpack_fp8x4_dev(packed, out);
#else
    const uint32_t lo = packed & 0x00FF00FFu;
    const uint32_t hi = (packed >> 8) & 0x00FF00FFu;
    const uint32_t h_even = ((lo & 0x00800080u) << 8) | ((lo & 0x007F007Fu) << 7);
    const uint32_t h_odd  = ((hi & 0x00800080u) << 8) | ((hi & 0x007F007Fu) << 7);
    const float2 fe = __half22float2(*reinterpret_cast<const __half2*>(&h_even));
    const float2 fo = __half22float2(*reinterpret_cast<const __half2*>(&h_odd));
    out[0] = fe.x; out[1] = fo.x; out[2] = fe.y; out[3] = fo.y;
#endif
}

__device__ __forceinline__ void unpack_fp8x4_to_h2_fast_dev(uint32_t packed, __half2& h0, __half2& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xFFFFu), __NV_E4M3);
    __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>((packed >> 16) & 0xFFFFu), __NV_E4M3);
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
#else
    const uint32_t lo = packed & 0x00FF00FFu;
    const uint32_t hi = (packed >> 8) & 0x00FF00FFu;
    const uint32_t h_even = ((lo & 0x00800080u) << 8) | ((lo & 0x007F007Fu) << 7);
    const uint32_t h_odd  = ((hi & 0x00800080u) << 8) | ((hi & 0x007F007Fu) << 7);
    // Interleave (e0, o0) -> h0 and (e1, o1) -> h1 via __byte_perm!
    uint32_t p0 = __byte_perm(h_even, h_odd, 0x5410);
    uint32_t p1 = __byte_perm(h_even, h_odd, 0x7632);
    h0 = *reinterpret_cast<const __half2*>(&p0);
    h1 = *reinterpret_cast<const __half2*>(&p1);
#endif
}

__device__ __forceinline__ void unpack_fp4x8_to_h2_fast_dev(
    uint32_t p, __half2& o0, __half2& o1, __half2& o2, __half2& o3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p & 0xFFu), __NV_E2M1);
    __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw r2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw r3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p >> 24) & 0xFFu), __NV_E2M1);
    o0 = *reinterpret_cast<const __half2*>(&r0);
    o1 = *reinterpret_cast<const __half2*>(&r1);
    o2 = *reinterpret_cast<const __half2*>(&r2);
    o3 = *reinterpret_cast<const __half2*>(&r3);
#else
    const uint32_t x0 = p & 0x000F000Fu;         // (n0, n4)
    const uint32_t x1 = (p >> 4) & 0x000F000Fu;  // (n1, n5)
    const uint32_t x2 = (p >> 8) & 0x000F000Fu;  // (n2, n6)
    const uint32_t x3 = (p >> 12) & 0x000F000Fu; // (n3, n7)
    const uint32_t h0 = ((x0 & 0x00080008u) << 12) | ((x0 & 0x00070007u) << 9); // (n0, n4)
    const uint32_t h1 = ((x1 & 0x00080008u) << 12) | ((x1 & 0x00070007u) << 9); // (n1, n5)
    const uint32_t h2 = ((x2 & 0x00080008u) << 12) | ((x2 & 0x00070007u) << 9); // (n2, n6)
    const uint32_t h3 = ((x3 & 0x00080008u) << 12) | ((x3 & 0x00070007u) << 9); // (n3, n7)
    uint32_t p0 = __byte_perm(h0, h1, 0x5410); // (n0, n1)
    uint32_t p1 = __byte_perm(h2, h3, 0x5410); // (n2, n3)
    uint32_t p2 = __byte_perm(h0, h1, 0x7632); // (n4, n5)
    uint32_t p3 = __byte_perm(h2, h3, 0x7632); // (n6, n7)
    o0 = *reinterpret_cast<const __half2*>(&p0);
    o1 = *reinterpret_cast<const __half2*>(&p1);
    o2 = *reinterpret_cast<const __half2*>(&p2);
    o3 = *reinterpret_cast<const __half2*>(&p3);
#endif
}

__device__ __forceinline__ void unpack_fp8x16_fast_dev(uint4 raw, float out[16]) {
    unpack_fp8x4_fast_dev(raw.x, out + 0);
    unpack_fp8x4_fast_dev(raw.y, out + 4);
    unpack_fp8x4_fast_dev(raw.z, out + 8);
    unpack_fp8x4_fast_dev(raw.w, out + 12);
}

__device__ __forceinline__ void unpack_fp8x16_dev(uint4 raw, float out[16]) {
    unpack_fp8x4_dev(raw.x, out + 0);
    unpack_fp8x4_dev(raw.y, out + 4);
    unpack_fp8x4_dev(raw.z, out + 8);
    unpack_fp8x4_dev(raw.w, out + 12);
}

// Bit-exact zero-branch IEEE FP4 E2M1x8 -> float[8] scaled by 2^-14 (1.0 on Blackwell SM120a!).
// ALL 16 E2M1 encodings (0, +/-0.5 subnormal, +/-1..6 normals) map EXACTLY to FP16 * 2^-14
// via 3 bitwise ops per pair — zero shared memory, zero bank conflicts, zero branches!
// Caller folds `kFp4FastUnpackScale` (16384.0f on SM<1200, 1.0f on SM120a) into row_scale2!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ constexpr float kFp4FastUnpackScale = 1.0f;
#else
__device__ constexpr float kFp4FastUnpackScale = 16384.0f;
#endif

__device__ __forceinline__ void unpack_fp4x8_fast_dev(uint32_t p, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // Blackwell SM120a native hardware intrinsic: cvt.rn.f16x2.e2m1x2 (2 E2M1 nibbles -> half2 in 1 inst!)
    __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p & 0xFFu), __NV_E2M1);
    __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw h3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p >> 24) & 0xFFu), __NV_E2M1);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#else
    // p holds 8 nibbles: [n0, n1, n2, n3, n4, n5, n6, n7] (lo nibble first per byte)
    const uint32_t x0 = p & 0x000F000Fu;         // (n0, n4)
    const uint32_t x1 = (p >> 4) & 0x000F000Fu;  // (n1, n5)
    const uint32_t x2 = (p >> 8) & 0x000F000Fu;  // (n2, n6)
    const uint32_t x3 = (p >> 12) & 0x000F000Fu; // (n3, n7)
    const uint32_t h0 = ((x0 & 0x00080008u) << 12) | ((x0 & 0x00070007u) << 9);
    const uint32_t h1 = ((x1 & 0x00080008u) << 12) | ((x1 & 0x00070007u) << 9);
    const uint32_t h2 = ((x2 & 0x00080008u) << 12) | ((x2 & 0x00070007u) << 9);
    const uint32_t h3 = ((x3 & 0x00080008u) << 12) | ((x3 & 0x00070007u) << 9);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    out[0] = f0.x; out[1] = f1.x; out[2] = f2.x; out[3] = f3.x;
    out[4] = f0.y; out[5] = f1.y; out[6] = f2.y; out[7] = f3.y;
#endif
}

// UE8M0 -> float with folded kFp8FastUnpackScale (2^8 on SM<89, 1 on SM89+): 1 single integer add + shift!
__device__ __forceinline__ float ue8m0_to_f32_fast_dev(uint8_t u8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __uint_as_float(static_cast<uint32_t>(u8) << 23);
#else
    return __uint_as_float((static_cast<uint32_t>(u8) + 8u) << 23);
#endif
}

__device__ __forceinline__ float fp8_e4m3_to_f32_fast_dev(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __nv_fp8x2_storage_t p = static_cast<__nv_fp8x2_storage_t>(b);
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(p, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h)).x;
#else
    const uint32_t u = static_cast<uint32_t>(b);
    const uint32_t h = ((u & 0x80u) << 8) | ((u & 0x7Fu) << 7);
    return __half2float(*reinterpret_cast<const __half*>(&h));
#endif
}

// Blackwell SM120a 128x4 scale-factor swizzle layout required by cublasLtMatmul
// for CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 (NVFP4) and VEC32_UE8M0 (MXFP8).
__device__ __forceinline__ size_t blk128x4_swizzle_offset(int r, int kb, int kb_pad) {
    const int rt = r >> 7;
    const int r_loc = r & 127;
    const int r_sub = r_loc >> 5;
    const int r_rem = r_loc & 31;
    const int kt = kb >> 2;
    const int k_loc = kb & 3;
    return (static_cast<size_t>(rt) * (kb_pad >> 2) + kt) * 512ULL +
           static_cast<size_t>(r_rem) * 16ULL +
           static_cast<size_t>(r_sub) * 4ULL + k_loc;
}

__device__ __forceinline__ uint8_t f32_amax_to_ue8m0_dev(float amax) {
    if (amax <= 1e-30f) return 0u;
    float target = amax / 448.0f;
    uint32_t bits = __float_as_uint(target);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) ++exp;
    return static_cast<uint8_t>(exp);
}

#endif // __CUDACC__

} // namespace d2c
