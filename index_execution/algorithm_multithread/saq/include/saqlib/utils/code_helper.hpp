// Modified.
#pragma once

#include <bits/stdc++.h>
#include <cstddef>
#include <immintrin.h>

#include <cstdint>
#include <memory>

#include "utils/memory.hpp"
#include "utils/space.hpp"

namespace saqlib::utils {

template <size_t kBits>
class CodeHelper {
    template <typename T>
    static void froce_compact(uint8_t *o_compact, T *o_raw, size_t num_dim) {
        for (size_t i = 0; i < num_dim * kBits / 8; i++) {
            o_compact[i] = 0;
        }
        size_t shift = 0;
        for (size_t d = 0; d < num_dim; d += 1) {
            auto t = o_raw[d];
            for (size_t i = 0; i < kBits; i++, t >>= 1) {
                o_compact[i] |= (t & 1) << shift;
            }
            ++shift;
            if (shift == 8) {
                shift = 0;
                o_compact += kBits;
            }
        }
        assert(shift == 0);
    }

    template <typename T>
    static void froce_decompact(const uint8_t *__restrict__ y, T *out, size_t D) {
        if (kBits == 0)
            return;
        uint8_t shift_v = 1;
        size_t y_p = 0;
        for (size_t d = 0; d < D; d++) {
            out[d] = 0;
            for (size_t i = 0; i < kBits; i++) {
                out[d] |= ((y[y_p + i] & shift_v) != 0) << i;
            }
            shift_v <<= 1;
            if (shift_v == 0) {
                shift_v = 1;
                y_p += kBits;
            }
        }
        assert(y_p == D * kBits / 8);
    }

  public:
    static void compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
        froce_compact(o_compact, o_raw, num_dim);
    }

    static void compacted_code16(uint8_t *o_compact, const uint16_t *o_raw16, size_t num_dim) {
        if constexpr (kBits == 0) {
            return;
        }
        auto o_raw8 = std::make_unique<uint8_t[]>(num_dim);
        if (kBits > 8) {
            for (size_t i = 0; i < num_dim; i++) {
                o_compact[i] = o_raw16[i] & 0xFF;
            }
            o_compact += num_dim;
            for (size_t i = 0; i < num_dim; i++) {
                o_raw8[i] = o_raw16[i] >> 8;
            }
            CodeHelper<kBits - 8>::compacted_code8(o_compact, o_raw8.get(), num_dim);
        } else {
            std::copy(o_raw16, o_raw16 + num_dim, o_raw8.get());
            compacted_code8(o_compact, o_raw8.get(), num_dim);
        }
    }

    static float compute_ip(const float *__restrict__ query, const uint8_t *__restrict__ y, size_t D) {
        if constexpr (kBits == 0)
            return 0;
        if constexpr (kBits > 8) {
            auto ip = CodeHelper<8>::compute_ip(query, y, D);
            return ip + 256 * CodeHelper<kBits - 8>::compute_ip(query, y + D, D);
        }
        auto rec = memory::make_unique_array<uint8_t>(D, 64);
        froce_decompact(y, rec.get(), D);
        return CodeHelper<8>::compute_ip(query, rec.get(), D);
    }
};

template <>
inline void CodeHelper<1>::compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    for (size_t i = 0; i < num_dim; i += 8) {
        o_compact[i / 8] = 0;
        for (size_t j = 0; j < 8; j++) {
            o_compact[i / 8] |= ((o_raw[i + j] & 1) << j);
        }
    }
}

template <>
inline float CodeHelper<1>::compute_ip(const float *__restrict__ query, const uint8_t *__restrict__ mask, size_t len) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (size_t i = 0; i < len; i += 16) {
        const auto m = mask + (i / 8);
        __mmask16 k = _cvtu32_mask16(m[0] + ((uint32_t)m[1] << 8));
        __m512 values = _mm512_maskz_load_ps(k, query + i);
        acc = _mm512_add_ps(acc, values);
    }
    return _mm512_reduce_add_ps(acc);
#else
    float ans = 0;
    for (size_t i = 0; i < len; i += 8) {
        auto m = mask[(i / 8)];
        for (int j = 0; j < 8; ++j) {
            if (m & (1 << j)) {
                ans += query[i + j];
            }
        }
    }
    return ans;
#endif
}

template <>
inline void CodeHelper<2>::compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    // Create a mask to isolate the two least significant bits of each byte
    __m128i mask = _mm_set1_epi8(0b00000011);

    // Process the data in chunks of 64 bytes
    for (size_t d = 0; d < num_dim; d += 64) {
        // Load 64 bytes of raw data into four 128-bit vectors
        __m128i vec_00_to_15 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw));
        __m128i vec_16_to_31 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 16));
        __m128i vec_32_to_47 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 32));
        __m128i vec_48_to_63 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 48));

        // Apply the mask to extract the two least significant bits from each vector
        vec_00_to_15 = _mm_and_si128(vec_00_to_15, mask);
        vec_16_to_31 = _mm_slli_epi16(_mm_and_si128(vec_16_to_31, mask), 2); // Shift left by 2 bits
        vec_32_to_47 = _mm_slli_epi16(_mm_and_si128(vec_32_to_47, mask), 4); // Shift left by 4 bits
        vec_48_to_63 = _mm_slli_epi16(_mm_and_si128(vec_48_to_63, mask), 6); // Shift left by 6 bits

        // Combine the processed vectors into a single compact representation
        __m128i compact = _mm_or_si128(
            _mm_or_si128(vec_00_to_15, vec_16_to_31),
            _mm_or_si128(vec_32_to_47, vec_48_to_63));

        // Store the compacted data into the output buffer
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact), compact);

        // Move to the next chunk of raw data and output buffer
        o_raw += 64;
        o_compact += 16;
    }
}

namespace _ch_simd {
#if defined(__AVX2__) && !defined(__AVX512F__)
inline float reduce_add(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
inline __m256 fmadd16_u8(__m256 sum, const float *qptr, __m128i bytes) {
    __m256i ilo = _mm256_cvtepu8_epi32(bytes);
    __m256i ihi = _mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8));
    __m256 ylo = _mm256_cvtepi32_ps(ilo);
    __m256 yhi = _mm256_cvtepi32_ps(ihi);
    __m256 xlo = _mm256_loadu_ps(qptr);
    __m256 xhi = _mm256_loadu_ps(qptr + 8);
    sum = _mm256_fmadd_ps(xlo, ylo, sum);
    sum = _mm256_fmadd_ps(xhi, yhi, sum);
    return sum;
}
// fmadd of 16 signed-byte codes (used by B=4).
inline __m256 fmadd16_s8(__m256 sum, const float *qptr, __m128i bytes) {
    __m256i ilo = _mm256_cvtepi8_epi32(bytes);
    __m256i ihi = _mm256_cvtepi8_epi32(_mm_srli_si128(bytes, 8));
    __m256 ylo = _mm256_cvtepi32_ps(ilo);
    __m256 yhi = _mm256_cvtepi32_ps(ihi);
    __m256 xlo = _mm256_load_ps(qptr);
    __m256 xhi = _mm256_load_ps(qptr + 8);
    sum = _mm256_fmadd_ps(xlo, ylo, sum);
    sum = _mm256_fmadd_ps(xhi, yhi, sum);
    return sum;
}
#endif
} // namespace _ch_simd

template <>
inline float CodeHelper<2>::compute_ip(const float *__restrict__ query, const uint8_t *__restrict__ y, size_t D) {
    uint8_t *o_compact = const_cast<uint8_t *>(y);
    __m128i mask = _mm_set1_epi8(0b00000011);
#if defined(__AVX512F__)
    __m512 sum = _mm512_setzero_ps();
    for (size_t i = 0; i < D; i += 64) {
        __m128i cpt = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact));
        __m128i v00 = _mm_and_si128(cpt, mask);
        __m128i v16 = _mm_and_si128(_mm_srli_epi16(cpt, 2), mask);
        __m128i v32 = _mm_and_si128(_mm_srli_epi16(cpt, 4), mask);
        __m128i v48 = _mm_and_si128(_mm_srli_epi16(cpt, 6), mask);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i +  0]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v00)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 16]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v16)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 32]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v32)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 48]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v48)), sum);
        o_compact += 16;
    }
    return _mm512_reduce_add_ps(sum);
#else
    __m256 sum = _mm256_setzero_ps();
    for (size_t i = 0; i < D; i += 64) {
        __m128i cpt = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact));
        __m128i v00 = _mm_and_si128(cpt, mask);
        __m128i v16 = _mm_and_si128(_mm_srli_epi16(cpt, 2), mask);
        __m128i v32 = _mm_and_si128(_mm_srli_epi16(cpt, 4), mask);
        __m128i v48 = _mm_and_si128(_mm_srli_epi16(cpt, 6), mask);
        sum = _ch_simd::fmadd16_u8(sum, &query[i +  0], v00);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 16], v16);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 32], v32);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 48], v48);
        o_compact += 16;
    }
    return _ch_simd::reduce_add(sum);
#endif
}

template <>
inline void CodeHelper<3>::compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    // Create a mask to isolate the two least significant bits of each byte
    __m128i mask = _mm_set1_epi8(0b11);
    // __m128i top_mask = _mm_set1_epi8(0b100);

    for (size_t d = 0; d < num_dim; d += 64) {
        // Load 64 bytes of raw data into four 128-bit vectors
        __m128i vec_00_to_15 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw));
        __m128i vec_16_to_31 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 16));
        __m128i vec_32_to_47 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 32));
        __m128i vec_48_to_63 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 48));

        // Apply the mask to extract the two least significant bits from each vector
        vec_00_to_15 = _mm_and_si128(vec_00_to_15, mask);
        vec_16_to_31 = _mm_slli_epi16(_mm_and_si128(vec_16_to_31, mask), 2);
        vec_32_to_47 = _mm_slli_epi16(_mm_and_si128(vec_32_to_47, mask), 4);
        vec_48_to_63 = _mm_slli_epi16(_mm_and_si128(vec_48_to_63, mask), 6);

        // Combine the processed vectors into a single compact representation
        __m128i compact = _mm_or_si128(
            _mm_or_si128(vec_00_to_15, vec_16_to_31),
            _mm_or_si128(vec_32_to_47, vec_48_to_63));

        // Store the compacted data into the output buffer
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact), compact);
        o_compact += 16;

        // Initialize top_bit to store the top bits of the raw data
        int64_t top_bit = 0;
        int64_t top_mask = 0x0101010101010101;
        // Extract the top bits from the raw data
        for (size_t i = 0; i < 64; i += 8) {
            int64_t cur_codes = *reinterpret_cast<const int64_t *>(o_raw + i);
            top_bit |= ((cur_codes >> 2) & top_mask) << (i / 8);
        }
        // Copy the top bits to the output buffer
        std::memcpy(o_compact, &top_bit, sizeof(int64_t));

        o_raw += 64;
        o_compact += 8;
    }
}

template <>
inline float CodeHelper<3>::compute_ip(const float *__restrict__ query, const uint8_t *__restrict__ y, size_t D) {
    uint8_t *o_compact = const_cast<uint8_t *>(y);
    __m128i mask = _mm_set1_epi8(0b11);
    __m128i top_mask = _mm_set1_epi8(0b100);
#if defined(__AVX512F__)
    __m512 sum = _mm512_setzero_ps();
#else
    __m256 sum = _mm256_setzero_ps();
#endif
    for (size_t i = 0; i < D; i += 64) {
        __m128i cpt = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact));
        o_compact += 16;
        int64_t top_bit = *reinterpret_cast<int64_t *>(o_compact);
        o_compact += 8;
        __m128i v00 = _mm_and_si128(cpt, mask);
        __m128i v16 = _mm_and_si128(_mm_srli_epi16(cpt, 2), mask);
        __m128i v32 = _mm_and_si128(_mm_srli_epi16(cpt, 4), mask);
        __m128i v48 = _mm_and_si128(_mm_srli_epi16(cpt, 6), mask);
        __m128i t00 = _mm_and_si128(_mm_set_epi64x(top_bit << 1, top_bit << 2), top_mask);
        __m128i t16 = _mm_and_si128(_mm_set_epi64x(top_bit >> 1, top_bit >> 0), top_mask);
        __m128i t32 = _mm_and_si128(_mm_set_epi64x(top_bit >> 3, top_bit >> 2), top_mask);
        __m128i t48 = _mm_and_si128(_mm_set_epi64x(top_bit >> 5, top_bit >> 4), top_mask);
        v00 = _mm_or_si128(t00, v00);
        v16 = _mm_or_si128(t16, v16);
        v32 = _mm_or_si128(t32, v32);
        v48 = _mm_or_si128(t48, v48);
#if defined(__AVX512F__)
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i +  0]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v00)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 16]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v16)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 32]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v32)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 48]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v48)), sum);
#else
        sum = _ch_simd::fmadd16_u8(sum, &query[i +  0], v00);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 16], v16);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 32], v32);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 48], v48);
#endif
    }
#if defined(__AVX512F__)
    return _mm512_reduce_add_ps(sum);
#else
    return _ch_simd::reduce_add(sum);
#endif
}

template <>
inline void CodeHelper<4>::compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    for (size_t j = 0; j < num_dim; j += 32) {
        __m128i vec_00_to_15 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw));
        __m128i vec_16_to_31 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 16));
        vec_16_to_31 = _mm_slli_epi16(vec_16_to_31, 4);

        __m128i compact = _mm_or_si128(vec_00_to_15, vec_16_to_31);

        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact), compact);

        o_raw += 32;
        o_compact += 16;
    }
}

template <>
inline float CodeHelper<4>::compute_ip(const float *__restrict__ x, const uint8_t *__restrict__ y, size_t D) {
    __m128i mask = _mm_set1_epi8(0b1111);
#if defined(__AVX512F__)
    __m512 sum = _mm512_setzero_ps();
    for (size_t i = 0; i < D; i += 32) {
        __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&y[i / 2]));
        __m128i b8 = a8;
        __m512 x1 = _mm512_load_ps(&x[i]);
        __m512 x2 = _mm512_load_ps(&x[i + 16]);
        a8 = _mm_and_si128(a8, mask);
        b8 = _mm_and_si128(_mm_srli_epi16(b8, 4), mask);
        __m512 af = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(a8));
        sum = _mm512_fmadd_ps(af, x1, sum);
        __m512 bf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b8));
        sum = _mm512_fmadd_ps(bf, x2, sum);
    }
    return _mm512_reduce_add_ps(sum);
#else
    __m256 sum = _mm256_setzero_ps();
    for (size_t i = 0; i < D; i += 32) {
        __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&y[i / 2]));
        __m128i b8 = a8;
        a8 = _mm_and_si128(a8, mask);
        b8 = _mm_and_si128(_mm_srli_epi16(b8, 4), mask);
        sum = _ch_simd::fmadd16_s8(sum, &x[i],      a8);
        sum = _ch_simd::fmadd16_s8(sum, &x[i + 16], b8);
    }
    return _ch_simd::reduce_add(sum);
#endif
}

template <>
inline void CodeHelper<5>::compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    CodeHelper<1>::compacted_code8(o_compact + (num_dim * 4 / 8), o_raw, num_dim);
    auto o4 = memory::make_unique_array<uint8_t>(num_dim, 16);
    for (size_t i = 0; i < num_dim; i++) {
        o4[i] = o_raw[i] >> 1;
    }
    CodeHelper<4>::compacted_code8(o_compact, o4.get(), num_dim);
}

template <>
inline float CodeHelper<5>::compute_ip(const float *__restrict__ query, const uint8_t *__restrict__ y, size_t D) {
    return 2 * CodeHelper<4>::compute_ip(query, y, D) + CodeHelper<1>::compute_ip(query, y + (D * 4 / 8), D);
}

template <>
inline void CodeHelper<6>::compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    __m128i mask2 = _mm_set1_epi8(0b11000000);
    __m128i mask4 = _mm_set1_epi8(0b00001111);
    for (size_t d = 0; d < num_dim; d += 64) {
        __m128i vec_00_to_15 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw));
        __m128i vec_16_to_31 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 16));
        __m128i vec_32_to_47 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 32));
        __m128i vec_48_to_63 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 48));

        __m128i compact = _mm_or_si128(
            vec_00_to_15, _mm_and_si128(_mm_slli_epi16(vec_32_to_47, 2), mask2));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact + 0), compact);

        compact = _mm_or_si128(
            vec_16_to_31, _mm_and_si128(_mm_slli_epi16(vec_48_to_63, 2), mask2));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact + 16), compact);

        compact = _mm_or_si128(
            _mm_and_si128(vec_32_to_47, mask4),
            _mm_slli_epi16(_mm_and_si128(vec_48_to_63, mask4), 4));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact + 32), compact);

        o_raw += 64;
        o_compact += 48;
    }
}

template <>
inline float CodeHelper<6>::compute_ip(const float *__restrict__ query, const uint8_t *__restrict__ y, size_t D) {
    uint8_t *o_compact = const_cast<uint8_t *>(y);
    __m128i mask6 = _mm_set1_epi8(0b00111111);
    __m128i mask2 = _mm_set1_epi8(0b00110000);
    __m128i mask4 = _mm_set1_epi8(0b00001111);
#if defined(__AVX512F__)
    __m512 sum = _mm512_setzero_ps();
#else
    __m256 sum = _mm256_setzero_ps();
#endif
    for (size_t i = 0; i < D; i += 64) {
        __m128i cpt1 = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact + 0));
        __m128i cpt2 = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact + 16));
        __m128i cpt3 = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact + 32));
        __m128i v00 = _mm_and_si128(cpt1, mask6);
        __m128i v16 = _mm_and_si128(cpt2, mask6);
        __m128i v32 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(cpt1, 2), mask2), _mm_and_si128(cpt3, mask4));
        __m128i v48 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(cpt2, 2), mask2),
                                   _mm_and_si128(_mm_srli_epi16(cpt3, 4), mask4));
#if defined(__AVX512F__)
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i +  0]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v00)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 16]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v16)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 32]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v32)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 48]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v48)), sum);
#else
        sum = _ch_simd::fmadd16_u8(sum, &query[i +  0], v00);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 16], v16);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 32], v32);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 48], v48);
#endif
        o_compact += 48;
    }
#if defined(__AVX512F__)
    return _mm512_reduce_add_ps(sum);
#else
    return _ch_simd::reduce_add(sum);
#endif
}

template <>
inline void CodeHelper<7>::compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    __m128i mask2 = _mm_set1_epi8(0b11000000);
    __m128i mask4 = _mm_set1_epi8(0b00001111);
    __m128i mask6 = _mm_set1_epi8(0b00111111);
    for (size_t d = 0; d < num_dim; d += 64) {
        __m128i vec_00_to_15 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw));
        __m128i vec_16_to_31 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 16));
        __m128i vec_32_to_47 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 32));
        __m128i vec_48_to_63 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(o_raw + 48));

        __m128i compact = _mm_or_si128(
            _mm_and_si128(vec_00_to_15, mask6),
            _mm_and_si128(_mm_slli_epi16(vec_32_to_47, 2), mask2));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact + 0), compact);

        compact = _mm_or_si128(
            _mm_and_si128(vec_16_to_31, mask6),
            _mm_and_si128(_mm_slli_epi16(vec_48_to_63, 2), mask2));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact + 16), compact);

        compact = _mm_or_si128(
            _mm_and_si128(vec_32_to_47, mask4),
            _mm_slli_epi16(_mm_and_si128(vec_48_to_63, mask4), 4));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o_compact + 32), compact);
        o_compact += 48;

        int64_t top_bit = 0;
        int64_t top_mask = 0x0101010101010101;
        for (size_t i = 0; i < 64; i += 8) {
            int64_t cur_codes = *reinterpret_cast<const int64_t *>(o_raw + i);
            top_bit |= ((cur_codes >> 6) & top_mask) << (i / 8);
        }
        std::memcpy(o_compact, &top_bit, sizeof(int64_t));

        o_compact += 8;
        o_raw += 64;
    }
}

template <>
inline float CodeHelper<7>::compute_ip(const float *__restrict__ query, const uint8_t *__restrict__ y, size_t D) {
    uint8_t *o_compact = const_cast<uint8_t *>(y);
    __m128i mask6 = _mm_set1_epi8(0b00111111);
    __m128i mask2 = _mm_set1_epi8(0b00110000);
    __m128i mask4 = _mm_set1_epi8(0b00001111);
    __m128i top_mask = _mm_set1_epi8(0b1000000);
#if defined(__AVX512F__)
    __m512 sum = _mm512_setzero_ps();
#else
    __m256 sum = _mm256_setzero_ps();
#endif
    for (size_t i = 0; i < D; i += 64) {
        __m128i cpt1 = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact + 0));
        __m128i cpt2 = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact + 16));
        __m128i cpt3 = _mm_loadu_si128(reinterpret_cast<__m128i *>(o_compact + 32));
        __m128i v00 = _mm_and_si128(cpt1, mask6);
        __m128i v16 = _mm_and_si128(cpt2, mask6);
        __m128i v32 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(cpt1, 2), mask2), _mm_and_si128(cpt3, mask4));
        __m128i v48 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(cpt2, 2), mask2),
                                   _mm_and_si128(_mm_srli_epi16(cpt3, 4), mask4));
        o_compact += 48;
        int64_t top_bit = *reinterpret_cast<int64_t *>(o_compact);
        o_compact += 8;
        v00 = _mm_or_si128(v00, _mm_and_si128(_mm_set_epi64x(top_bit << 5, top_bit << 6), top_mask));
        v16 = _mm_or_si128(v16, _mm_and_si128(_mm_set_epi64x(top_bit << 3, top_bit << 4), top_mask));
        v32 = _mm_or_si128(v32, _mm_and_si128(_mm_set_epi64x(top_bit << 1, top_bit << 2), top_mask));
        v48 = _mm_or_si128(v48, _mm_and_si128(_mm_set_epi64x(top_bit >> 1, top_bit << 0), top_mask));
#if defined(__AVX512F__)
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i +  0]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v00)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 16]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v16)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 32]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v32)), sum);
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(&query[i + 48]),
                              _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v48)), sum);
#else
        sum = _ch_simd::fmadd16_u8(sum, &query[i +  0], v00);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 16], v16);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 32], v32);
        sum = _ch_simd::fmadd16_u8(sum, &query[i + 48], v48);
#endif
    }
#if defined(__AVX512F__)
    return _mm512_reduce_add_ps(sum);
#else
    return _ch_simd::reduce_add(sum);
#endif
}

template <>
inline void CodeHelper<8>::compacted_code8(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    std::memcpy(o_compact, o_raw, sizeof(uint8_t) * num_dim);
}

template <>
inline float CodeHelper<8>::compute_ip(const float *__restrict__ x, const uint8_t *__restrict__ y, size_t D) {
#if defined(__AVX512F__)
    __m512 sum = _mm512_setzero_ps();
    for (size_t i = 0; i < D; i += 16) {
        __m512 xx = _mm512_load_ps(&x[i]);
        __m512 yy =
            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((__m128i *)&y[i])));
        sum = _mm512_fmadd_ps(xx, yy, sum);
    }
    return _mm512_reduce_add_ps(sum);
#else
    __m256 sum = _mm256_setzero_ps();
    for (size_t i = 0; i < D; i += 16) {
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&y[i]));
        sum = _ch_simd::fmadd16_u8(sum, &x[i], b);
    }
    return _ch_simd::reduce_add(sum);
#endif
}

// template <size_t bits>
// inline void CodeHelper<bits>::compacted_code16(uint8_t *o_compact, const uint16_t *o_raw16, size_t num_dim)

// template <size_t bits>
// inline float CodeHelper<bits>::compute_ip(const float *__restrict__ query, const uint8_t *__restrict__ y, size_t D)

inline auto get_IP_FUNC(int bits) -> float (*)(const float *__restrict__, const uint8_t *__restrict__, size_t) {
    switch (bits) {
    case 0:
        return CodeHelper<0>::compute_ip;
    case 1:
        return CodeHelper<1>::compute_ip;
    case 2:
        return CodeHelper<2>::compute_ip;
    case 3:
        return CodeHelper<3>::compute_ip;
    case 4:
        return CodeHelper<4>::compute_ip;
    case 5:
        return CodeHelper<5>::compute_ip;
    case 6:
        return CodeHelper<6>::compute_ip;
    case 7:
        return CodeHelper<7>::compute_ip;
    case 8:
        return CodeHelper<8>::compute_ip;
    case 9:
        return CodeHelper<9>::compute_ip;
    case 10:
        return CodeHelper<10>::compute_ip;
    case 11:
        return CodeHelper<11>::compute_ip;
    case 12:
        return CodeHelper<12>::compute_ip;
    case 13:
        return CodeHelper<13>::compute_ip;
    case 14:
        return CodeHelper<14>::compute_ip;
    case 15:
        return CodeHelper<15>::compute_ip;
    case 16:
        return CodeHelper<16>::compute_ip;
    default:
        std::cerr << "Error: Unsupported bits: " << bits << std::endl;
        assert(false);
    }
    return nullptr;
}

inline auto get_compacted_code16_func(int bits) -> void (*)(uint8_t *o_compact, const uint16_t *o_raw, size_t num_dim) {
    switch (bits) {
    case 0:
        return CodeHelper<0>::compacted_code16;
    case 1:
        return CodeHelper<1>::compacted_code16;
    case 2:
        return CodeHelper<2>::compacted_code16;
    case 3:
        return CodeHelper<3>::compacted_code16;
    case 4:
        return CodeHelper<4>::compacted_code16;
    case 5:
        return CodeHelper<5>::compacted_code16;
    case 6:
        return CodeHelper<6>::compacted_code16;
    case 7:
        return CodeHelper<7>::compacted_code16;
    case 8:
        return CodeHelper<8>::compacted_code16;
    case 9:
        return CodeHelper<9>::compacted_code16;
    case 10:
        return CodeHelper<10>::compacted_code16;
    case 11:
        return CodeHelper<11>::compacted_code16;
    case 12:
        return CodeHelper<12>::compacted_code16;
    case 13:
        return CodeHelper<13>::compacted_code16;
    case 14:
        return CodeHelper<14>::compacted_code16;
    case 15:
        return CodeHelper<15>::compacted_code16;
    case 16:
        return CodeHelper<16>::compacted_code16;
    default:
        assert(false);
    }
    return nullptr;
}

inline auto get_compacted_code8_func(int bits) -> void (*)(uint8_t *o_compact, const uint8_t *o_raw, size_t num_dim) {
    switch (bits) {
    case 0:
        return CodeHelper<0>::compacted_code8;
    case 1:
        return CodeHelper<1>::compacted_code8;
    case 2:
        return CodeHelper<2>::compacted_code8;
    case 3:
        return CodeHelper<3>::compacted_code8;
    case 4:
        return CodeHelper<4>::compacted_code8;
    case 5:
        return CodeHelper<5>::compacted_code8;
    case 6:
        return CodeHelper<6>::compacted_code8;
    case 7:
        return CodeHelper<7>::compacted_code8;
    case 8:
        return CodeHelper<8>::compacted_code8;
    case 9:
        return CodeHelper<9>::compacted_code8;
    case 10:
        return CodeHelper<10>::compacted_code8;
    case 11:
        return CodeHelper<11>::compacted_code8;
    case 12:
        return CodeHelper<12>::compacted_code8;
    case 13:
        return CodeHelper<13>::compacted_code8;
    case 14:
        return CodeHelper<14>::compacted_code8;
    case 15:
        return CodeHelper<15>::compacted_code8;
    case 16:
        return CodeHelper<16>::compacted_code8;
    default:
        assert(false);
    }
    return nullptr;
}
} // namespace saqlib::utils
