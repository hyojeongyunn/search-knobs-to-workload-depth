// Modified.
#pragma once

#include <bit>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <stdint.h>

#include <glog/logging.h>

#include "defines.hpp"
#include "quantization/caq/caq_estimator.hpp"
#include "quantization/cluster_data.hpp"
#include "quantization/config.h"
#include "quantization/saq_data.hpp"
#include "quantization/saq_estimator.hpp"
#include "utils/memory.hpp"
#include "utils/pool.hpp"

namespace saqlib {
template <DistType kDistType = DistType::Any>
class SAQSearcher : public SaqCluEstimator<kDistType> {
    using SaqCluEstimator<kDistType>::FAST_ARRAY;
    using SaqCluEstimator<kDistType>::estimators_;

    float *clu_dist_;
    SimdF32 *clu_dist512_;
    QueryRuntimeMetrics runtime_metrics_;

  public:
    SAQSearcher(const SaqData &data, const SearcherConfig &searcher_cfg, const Eigen::RowVectorXf &query)
        : SaqCluEstimator<kDistType>(data, searcher_cfg, query) {
        CHECK(kDistType == DistType::Any || kDistType == searcher_cfg.dist_type) << "distance type mismatch";
        auto clus_num = data.base_datas.size();
        clu_dist_ = memory::align_mm<64, float>(clus_num * KFastScanSize);
        clu_dist512_ = memory::align_mm<64, SimdF32>(clus_num * FAST_ARRAY);
    }

    ~SAQSearcher() {
        std::free(clu_dist512_);
        std::free(clu_dist_);
    }

    auto getRuntimeMetrics() const {
        return runtime_metrics_;
    }

    /**
     * @brief Search for nearest neighbors in multiple clusters
     *
     * Performs approximate nearest neighbor search using SAQ quantization with
     * multi-stage filtering: variance estimation, fast distance computation,
     * and accurate distance refinement. Supports optional variance-based pruning.
     *
     * @tparam enable_var Enable variance estimation for early pruning (default: true)
     * @param saq_clust Pointer to SAQ cluster data containing quantized vectors
     * @param KNNs Reference to result pool for storing k-nearest neighbors
     */
    template <bool enable_var = true>
    void searchCluster(const SaqCluData *saq_clust, utils::ResultPool &KNNs) {
        auto clus_num = saq_clust->num_segments_;
        CHECK_EQ(clus_num, estimators_.size());

        if (clus_num == 1) {
            scanCluster(&saq_clust->get_segment(0), KNNs);
            return;
        }

        // 0. prepare current cluster
        this->prepare(saq_clust);

        auto num_blocks = saq_clust->num_blocks_;
        float distk = KNNs.distk();
        const auto num_points = saq_clust->num_vec_;

        float PORTABLE_ALIGN64 curr_dist[KFastScanSize];
        SimdF32 curr_dist512[FAST_ARRAY];
        for (size_t blk_idx = 0; blk_idx < num_blocks; ++blk_idx) {
#if defined(__AVX512F__)
            for (size_t i = 0; i < FAST_ARRAY; i++) curr_dist512[i] = _mm512_setzero_ps();
#else
            for (size_t i = 0; i < FAST_ARRAY; i++) curr_dist512[i] = _mm256_setzero_ps();
#endif

            const auto blk_begin = blk_idx * KFastScanSize;
            float mi = std::numeric_limits<float>::max();

            // 1. computes distance estimates using variance information for early pruning.
            if constexpr (enable_var) {
                for (size_t c_i = 0; c_i < clus_num; ++c_i) {
                    auto &estimator = estimators_[c_i];
                    auto cd = &clu_dist512_[c_i * FAST_ARRAY];
                    estimator.varsEstDist(blk_idx, cd);
#if defined(__AVX512F__)
                    for (size_t i = 0; i < FAST_ARRAY; i++)
                        curr_dist512[i] = _mm512_add_ps(curr_dist512[i], cd[i]);
#else
                    for (size_t i = 0; i < FAST_ARRAY; i++)
                        curr_dist512[i] = _mm256_add_ps(curr_dist512[i], cd[i]);
#endif
                }
#if defined(__AVX512F__)
                mi = _mm512_reduce_min_ps(_mm512_min_ps(curr_dist512[0], curr_dist512[1]));
#else
                alignas(64) float tmp[KFastScanSize];
                for (size_t i = 0; i < FAST_ARRAY; i++) _mm256_store_ps(tmp + i * 8, curr_dist512[i]);
                mi = tmp[0];
                for (size_t j = 1; j < KFastScanSize; j++) if (tmp[j] < mi) mi = tmp[j];
#endif
                if (mi > distk) continue;
            }

            // 2. use 1st bit to compute fast distance
            for (size_t c_i = 0; c_i < clus_num; ++c_i) {
                auto &cur_cluster = saq_clust->get_segment(c_i);
                auto &estimator = estimators_[c_i];
                auto cd = &clu_dist512_[c_i * FAST_ARRAY];

                if (cur_cluster.num_bits_ == 0)
                    continue;
                if constexpr (enable_var) {
#if defined(__AVX512F__)
                    for (size_t i = 0; i < FAST_ARRAY; i++)
                        curr_dist512[i] = _mm512_sub_ps(curr_dist512[i], cd[i]);
#else
                    for (size_t i = 0; i < FAST_ARRAY; i++)
                        curr_dist512[i] = _mm256_sub_ps(curr_dist512[i], cd[i]);
#endif
                }

                estimator.compFastDist(blk_idx, cd);
#if defined(__AVX512F__)
                for (size_t i = 0; i < FAST_ARRAY; i++)
                    curr_dist512[i] = _mm512_add_ps(curr_dist512[i], cd[i]);
#else
                for (size_t i = 0; i < FAST_ARRAY; i++)
                    curr_dist512[i] = _mm256_add_ps(curr_dist512[i], cd[i]);
#endif

#if defined(__AVX512F__)
                mi = _mm512_reduce_min_ps(_mm512_min_ps(curr_dist512[0], curr_dist512[1]));
#else
                alignas(64) float tmp[KFastScanSize];
                for (size_t i = 0; i < FAST_ARRAY; i++) _mm256_store_ps(tmp + i * 8, curr_dist512[i]);
                mi = tmp[0];
                for (size_t j = 1; j < KFastScanSize; j++) if (tmp[j] < mi) mi = tmp[j];
#endif
                if (mi > distk) break;
            }

            // 3. use full bits to compute accurate distance
            if (mi <= distk) {
#if defined(__AVX512F__)
                for (size_t i = 0; i < FAST_ARRAY; i++)
                    _mm512_store_ps(curr_dist + i * 16, curr_dist512[i]);
                for (size_t c_i = 0; c_i < clus_num; ++c_i) {
                    for (size_t i = 0; i < FAST_ARRAY; i++)
                        _mm512_store_ps(clu_dist_ + c_i * KFastScanSize + i * 16,
                                        clu_dist512_[c_i * FAST_ARRAY + i]);
                }
#else
                for (size_t i = 0; i < FAST_ARRAY; i++)
                    _mm256_store_ps(curr_dist + i * 8, curr_dist512[i]);
                for (size_t c_i = 0; c_i < clus_num; ++c_i) {
                    for (size_t i = 0; i < FAST_ARRAY; i++)
                        _mm256_store_ps(clu_dist_ + c_i * KFastScanSize + i * 8,
                                        clu_dist512_[c_i * FAST_ARRAY + i]);
                }
#endif
                for (size_t j = 0; j < KFastScanSize; ++j) {
                    if (curr_dist[j] < distk) {
                        auto idx = blk_begin + j;
                        if (idx >= num_points) {
                            break;
                        }
                        float acc_dist = curr_dist[j];
                        for (size_t c_i = 0; c_i < clus_num; ++c_i) {
                            auto &estimator = estimators_[c_i];
                            acc_dist += estimator.compAccurateDist(idx) - clu_dist_[c_i * KFastScanSize + j];
                            if (acc_dist >= distk) {
                                break;
                            }
                        }
                        KNNs.insert(saq_clust->ids()[idx], acc_dist);
                        distk = KNNs.distk();
                    }
                }
            }
        }

        runtime_metrics_.fast_bitsum = 0;
        runtime_metrics_.acc_bitsum = 0;
        for (size_t c_i = 0; c_i < clus_num; ++c_i) {
            auto &estimator = estimators_[c_i];
            auto metrics = estimator.getRuntimeMetrics();
            runtime_metrics_.acc_bitsum += metrics.acc_bitsum;
            runtime_metrics_.fast_bitsum += metrics.fast_bitsum;
        }
        runtime_metrics_.total_comp_cnt += num_blocks * KFastScanSize;
    }

  private:
    void scanCluster(const CAQClusterData *clusters, utils::ResultPool &KNNs) {
        auto &estimator = estimators_[0];
        estimator.prepare(clusters);

        float distk = KNNs.distk();

        auto num_blocks = clusters->num_blocks();

        SimdF32 est_dist[FAST_ARRAY];
        for (size_t blk_idx = 0; blk_idx < num_blocks; ++blk_idx) {
            auto curr_num_points = (blk_idx == num_blocks - 1) ? clusters->num_vec_ % KFastScanSize : KFastScanSize;

            estimator.compFastDist(blk_idx, est_dist);

#if defined(__AVX512F__)
            __m512 simd_distk = _mm512_set1_ps(distk);
            uint32_t mask = ((uint32_t)_mm512_cmp_ps_mask(est_dist[0], simd_distk, 1)) |
                            ((uint32_t)_mm512_cmp_ps_mask(est_dist[1], simd_distk, 1) << 16);
#else
            alignas(64) float tmp[KFastScanSize];
            for (size_t i = 0; i < FAST_ARRAY; i++) _mm256_store_ps(tmp + i * 8, est_dist[i]);
            uint32_t mask = 0;
            for (size_t j = 0; j < KFastScanSize; j++) {
                if (tmp[j] < distk) mask |= (1u << j);
            }
#endif
            mask &= ((1ull << curr_num_points) - 1);

            while (mask) {
                uint32_t j = std::countr_zero(mask);
                uint32_t lb = 1u << j;
                auto idx = KFastScanSize * blk_idx + j;
                mask -= lb;
                PID id = clusters->ids()[idx];
                auto ex_dist = estimator.compAccurateDist(idx);
                KNNs.insert(id, ex_dist);
                distk = KNNs.distk();
            }
        }

        auto metrics = estimator.getRuntimeMetrics();
        runtime_metrics_.total_comp_cnt += num_blocks * KFastScanSize;
        runtime_metrics_.acc_bitsum = metrics.acc_bitsum;
        runtime_metrics_.fast_bitsum = metrics.fast_bitsum;
    }
};
} // namespace saqlib
