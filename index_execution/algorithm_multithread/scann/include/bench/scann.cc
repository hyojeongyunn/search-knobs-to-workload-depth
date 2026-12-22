#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/types/span.h"
#include "scann/base/single_machine_factory_options.h"
#include "scann/data_format/datapoint.h"
#include "scann/partitioning/partitioner.pb.h"
#include "scann/scann_ops/cc/scann.h"
#include "scann/trees/kmeans_tree/kmeans_tree.pb.h"
#include "scann/utils/intrinsics/flags.h"
#include "scann/utils/types.h"

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --query <query_file> --tsv_out <output_file>"
              << " --num_leaves <num_leaves> --num_leaves_to_search <default_leaves>"
              << " --leaves_spec \"K1:v1,v2,...;K2:v1,v2,...;...\""
              << " [--dist <l2|ip>] [--training_threads <n>] [--num_threads \"t1,t2,...\"]"
              << " [--anisotropic_threshold <T|nan>] (default 0.2)\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.bin --query query.bin --tsv_out results.tsv"
              << " --dist ip --num_leaves 1024 --num_leaves_to_search 64"
              << " --leaves_spec \"10:32,64,128;100:256,512,1024\" --num_threads \"1,4,8,16,32\"\n";
}

// Force AVX2-only SIMD level for fair benchmarking.
static void force_avx2_only() {
    using namespace research_scann::flags_internal;
    auto set = [](const char* name, bool& flag, bool value) {
        if (flag != value) {
            std::cout << "[SIMD] " << name << ": " << (flag ? "True" : "False")
                      << " -> " << (value ? "True" : "False") << "\n";
        }
        flag = value;
    };
    set("avx2", should_use_avx2, true);
    set("avx512", should_use_avx512, false);
    set("avx512_vnni", should_use_avx512_vnni, false);
    set("amx", should_use_amx, false);
    std::cout << "[SIMD] Running with: avx2=" << (should_use_avx2 ? "True" : "False")
              << ", avx512=" << (should_use_avx512 ? "True" : "False") << "\n";
}

static std::vector<std::pair<uint32_t, std::vector<uint32_t>>>
parse_k_spec(const std::string& spec) {
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> result;
    std::stringstream ss(spec);
    std::string group;
    while (std::getline(ss, group, ';')) {
        if (group.empty()) continue;
        auto colon = group.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error("spec group missing ':' -> '" + group + "'");
        }
        uint32_t k = static_cast<uint32_t>(std::atoi(group.substr(0, colon).c_str()));
        if (k == 0) throw std::runtime_error("K must be > 0 in spec group: " + group);
        std::vector<uint32_t> values;
        std::stringstream vs(group.substr(colon + 1));
        std::string v;
        while (std::getline(vs, v, ',')) {
            if (v.empty()) continue;
            uint32_t val = static_cast<uint32_t>(std::atoi(v.c_str()));
            if (val == 0) throw std::runtime_error("value must be > 0 in spec group: " + group);
            values.push_back(val);
        }
        if (values.empty()) {
            throw std::runtime_error("empty value list for K=" + std::to_string(k));
        }
        result.push_back({k, values});
    }
    if (result.empty()) throw std::runtime_error("empty --leaves_spec");
    return result;
}

static std::vector<int>
parse_thread_list(const std::string& spec) {
    std::vector<int> result;
    std::stringstream ss(spec);
    std::string v;
    while (std::getline(ss, v, ',')) {
        if (v.empty()) continue;
        int nthreads = std::atoi(v.c_str());
        if (nthreads <= 0) throw std::runtime_error("thread count must be > 0: " + v);
        result.push_back(nthreads);
    }
    if (result.empty()) throw std::runtime_error("empty --num_threads");
    return result;
}

bool read_bin_metadata(const std::string& filename, size_t& num_points, size_t& dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file: " << filename << "\n";
        return false;
    }
    uint32_t npts, ndim;
    file.read(reinterpret_cast<char*>(&npts), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&ndim), sizeof(uint32_t));
    if (!file.good()) {
        std::cerr << "Error: Cannot read metadata from: " << filename << "\n";
        return false;
    }
    num_points = npts;
    dim = ndim;
    return true;
}

bool load_bin_data(const std::string& filename, float* data, size_t num_points, size_t dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file: " << filename << "\n";
        return false;
    }
    file.seekg(2 * sizeof(uint32_t), std::ios::beg);
    size_t total_size = num_points * dim;
    file.read(reinterpret_cast<char*>(data), total_size * sizeof(float));
    if (!file.good()) {
        std::cerr << "Error: Cannot read data from: " << filename << "\n";
        return false;
    }
    return true;
}

// --anisotropic_threshold: a positive number, or "nan" (plain PQ, no anisotropic encoding).
static double parse_anisotropic_threshold(const std::string& s) {
    std::string lower;
    for (char c : s) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (lower == "nan" || lower == "none" || lower == "off") return std::nan("");
    size_t pos = 0;
    double v = std::stod(s, &pos);
    if (pos != s.size()) throw std::runtime_error("not a number: " + s);
    if (!(v > 0.0) || !std::isfinite(v)) throw std::runtime_error("threshold must be > 0 (or nan): " + s);
    return v;
}

static std::string noise_shaping_threshold_text(double t) {
    if (std::isnan(t)) return "nan";
    std::ostringstream os;
    os << std::setprecision(17) << t;
    return os.str();
}

// Same config text proto that scann_builder.py generates for the Python driver's arguments.
static std::string make_scann_config(uint32_t num_neighbors, const std::string& dist,
                                     size_t dim, uint32_t num_leaves,
                                     uint32_t num_leaves_to_search,
                                     size_t training_sample_size,
                                     double anisotropic_threshold) {
    const bool dot_product = (dist == "ip");
    const std::string distance_measure = dot_product
        ? "{distance_measure: \"DotProductDistance\"}"
        : "{distance_measure: \"SquaredL2Distance\"}";

    std::ostringstream cfg;
    cfg << "\n      num_neighbors: " << num_neighbors
        << "\n      distance_measure " << distance_measure << "\n";

    cfg << "\n      partitioning {"
        << "\n        num_children: " << num_leaves
        << "\n        min_cluster_size: 50"
        << "\n        max_clustering_iterations: 12"
        << "\n        single_machine_center_initialization: RANDOM_INITIALIZATION"
        << "\n        partitioning_distance {"
        << "\n          distance_measure: \"SquaredL2Distance\""
        << "\n        }"
        << "\n        query_spilling {"
        << "\n          spilling_type: FIXED_NUMBER_OF_CENTERS"
        << "\n          max_spill_centers: " << num_leaves_to_search
        << "\n        }"
        << "\n        expected_sample_size: " << training_sample_size
        << "\n        query_tokenization_distance_override " << distance_measure
        << "\n        partitioning_type: GENERIC"
        << "\n        query_tokenization_type: FLOAT"
        << "\n      }\n";

    const int dimensions_per_block = 2;
    const size_t full_blocks = dim / dimensions_per_block;
    const size_t partial_block_dims = dim % dimensions_per_block;
    const bool residual_quantization = dot_product;
    const bool global_topn =
        (full_blocks + (partial_block_dims > 0 ? 1 : 0)) <= 256 && residual_quantization;

    std::ostringstream proj;
    if (partial_block_dims == 0) {
        proj << "\n            input_dim: " << dim
             << "\n            projection_type: CHUNK"
             << "\n            num_blocks: " << full_blocks
             << "\n            num_dims_per_block: " << dimensions_per_block;
    } else {
        proj << "\n            input_dim: " << dim
             << "\n            projection_type: VARIABLE_CHUNK"
             << "\n            variable_blocks {"
             << "\n              num_blocks: " << full_blocks
             << "\n              num_dims_per_block: " << dimensions_per_block
             << "\n            }"
             << "\n            variable_blocks {"
             << "\n              num_blocks: 1"
             << "\n              num_dims_per_block: " << partial_block_dims
             << "\n            }";
    }

    cfg << "\n      hash {"
        << "\n        asymmetric_hash {"
        << "\n          lookup_type: INT8_LUT16"
        << "\n          use_residual_quantization: " << (residual_quantization ? "true" : "false")
        << "\n          use_global_topn: " << (global_topn ? "true" : "false")
        << "\n          quantization_distance {"
        << "\n            distance_measure: \"SquaredL2Distance\""
        << "\n          }"
        << "\n          num_clusters_per_block: 16"
        << "\n          projection {" << proj.str()
        << "\n          }"
        << "\n          fixed_point_lut_conversion_options {"
        << "\n            float_to_int_conversion_method: ROUND"
        << "\n          }"
        << "\n          noise_shaping_threshold: " << noise_shaping_threshold_text(anisotropic_threshold)
        << "\n          expected_sample_size: 100000"
        << "\n          max_clustering_iterations: 10"
        << "\n        }"
        << "\n      }\n";
    return cfg.str();
}

int main(int argc, char** argv) {
    std::string data_file, query_file, tsv_out, spec_str;
    std::string dist = "ip";
    std::string thread_spec = "1";
    std::string anisotropic_spec = "0.2";
    uint32_t num_leaves = 0;
    uint32_t num_leaves_to_search = 0;
    int training_threads = 0;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_file = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc) tsv_out = argv[++i];
        else if (arg == "--dist" && i + 1 < argc) dist = argv[++i];
        else if (arg == "--num_leaves" && i + 1 < argc) num_leaves = std::atoi(argv[++i]);
        else if (arg == "--num_leaves_to_search" && i + 1 < argc) num_leaves_to_search = std::atoi(argv[++i]);
        else if (arg == "--training_threads" && i + 1 < argc) training_threads = std::atoi(argv[++i]);
        else if (arg == "--leaves_spec" && i + 1 < argc) spec_str = argv[++i];
        else if (arg == "--num_threads" && i + 1 < argc) thread_spec = argv[++i];
        else if (arg == "--anisotropic_threshold" && i + 1 < argc) anisotropic_spec = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out.empty() ||
        num_leaves == 0 || num_leaves_to_search == 0 || spec_str.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }

    if (dist != "l2" && dist != "ip") {
        std::cerr << "Error: Invalid distance metric '" << dist << "'. Must be 'l2' or 'ip'\n";
        print_usage(argv[0]);
        return 1;
    }
    if (training_threads < 0) {
        std::cerr << "Error: --training_threads must be >= 0\n";
        return 1;
    }

    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> k_spec;
    try {
        k_spec = parse_k_spec(spec_str);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing --leaves_spec: " << e.what() << "\n";
        return 1;
    }

    std::vector<int> thread_list;
    try {
        thread_list = parse_thread_list(thread_spec);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing --num_threads: " << e.what() << "\n";
        return 1;
    }

    double anisotropic_threshold;
    try {
        anisotropic_threshold = parse_anisotropic_threshold(anisotropic_spec);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing --anisotropic_threshold: " << e.what() << "\n";
        return 1;
    }
    const std::string anisotropic_text =
        std::isnan(anisotropic_threshold) ? "nan" : anisotropic_spec;

    force_avx2_only();

    try {
        size_t data_num, data_dim;
        if (!read_bin_metadata(data_file, data_num, data_dim)) return 1;

        size_t query_num, query_dim;
        if (!read_bin_metadata(query_file, query_num, query_dim)) return 1;

        if (data_dim != query_dim) {
            std::cerr << "Error: Data dimension (" << data_dim
                      << ") != Query dimension (" << query_dim << ")\n";
            return 1;
        }

        std::cout << "Data:  " << data_num << " points, " << data_dim << " dims\n";
        std::cout << "Query: " << query_num << " points, " << query_dim << " dims\n";
        std::cout << "Thread list: ";
        for (size_t i = 0; i < thread_list.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << thread_list[i];
        }
        std::cout << "\n";
        std::cout << "K spec:\n";
        for (const auto& [k, values] : k_spec) {
            std::cout << "  K=" << k << " -> leaves_to_search: [";
            for (size_t i = 0; i < values.size(); i++) {
                if (i > 0) std::cout << ", ";
                std::cout << values[i];
            }
            std::cout << "]\n";
        }

        std::cout << "Loading data...\n";
        std::vector<float> data(data_num * data_dim);
        if (!load_bin_data(data_file, data.data(), data_num, data_dim)) return 1;

        std::vector<float> queries(query_num * query_dim);
        if (!load_bin_data(query_file, queries.data(), query_num, query_dim)) return 1;

        // Train with the largest K in the spec so the reranker can serve every K.
        uint32_t train_K = 0;
        for (const auto& [k, values] : k_spec) train_K = std::max(train_K, k);
        const size_t training_sample_size = std::min<size_t>(data_num, 250000);
        const std::string distance_name = (dist == "ip") ? "dot_product" : "squared_l2";

        std::cout << "Building ScaNN index: num_leaves=" << num_leaves
                  << ", num_leaves_to_search=" << num_leaves_to_search
                  << ", dist=" << distance_name << ", train_K=" << train_K
                  << ", anisotropic_threshold=" << anisotropic_text << "\n";

        const std::string config = make_scann_config(train_K, dist, data_dim, num_leaves,
                                                     num_leaves_to_search, training_sample_size,
                                                     anisotropic_threshold);

        research_scann::ScannInterface scann;
        auto build_start = std::chrono::high_resolution_clock::now();
        {
            auto status = scann.Initialize(
                absl::MakeConstSpan(data.data(), data.size()),
                static_cast<research_scann::DatapointIndex>(data_num),
                config, training_threads);
            if (!status.ok()) {
                std::cerr << "Error initializing searcher: " << status.ToString() << "\n";
                return 1;
            }
        }
        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms\n";

        // Release ScaNN's idle batched-search thread pool so only the OpenMP threads run.
        scann.SetNumThreads(0);

        std::vector<float> centroids;
        std::vector<int64_t> leaf_sizes;
        size_t num_centroids = 0;
        {
            auto opts_or = scann.ExtractOptions();
            if (!opts_or.ok()) {
                std::cerr << "Error extracting options: " << opts_or.status().ToString() << "\n";
                return 1;
            }
            const auto& opts = opts_or.value();
            if (opts.serialized_partitioner == nullptr || !opts.serialized_partitioner->has_kmeans()) {
                std::cerr << "Error: searcher has no serialized KMeans partitioner\n";
                return 1;
            }
            const auto& root = opts.serialized_partitioner->kmeans().kmeans_tree().root();
            num_centroids = root.centers_size();
            centroids.resize(num_centroids * data_dim);
            for (size_t c = 0; c < num_centroids; c++) {
                const auto& center = root.centers(c);
                if (center.dimension_size() > 0) {
                    if (static_cast<size_t>(center.dimension_size()) != data_dim) {
                        std::cerr << "Error: centroid dim mismatch\n";
                        return 1;
                    }
                    for (size_t d = 0; d < data_dim; d++)
                        centroids[c * data_dim + d] = static_cast<float>(center.dimension(d));
                } else {
                    if (static_cast<size_t>(center.float_dimension_size()) != data_dim) {
                        std::cerr << "Error: centroid dim mismatch\n";
                        return 1;
                    }
                    for (size_t d = 0; d < data_dim; d++)
                        centroids[c * data_dim + d] = center.float_dimension(d);
                }
            }
            if (opts.datapoints_by_token == nullptr) {
                std::cerr << "Error: searcher has no datapoints_by_token\n";
                return 1;
            }
            leaf_sizes.assign(num_centroids, 0);
            for (size_t t = 0; t < opts.datapoints_by_token->size() && t < num_centroids; t++)
                leaf_sizes[t] = static_cast<int64_t>((*opts.datapoints_by_token)[t].size());
        }
        {
            int64_t mn = leaf_sizes.empty() ? 0 : *std::min_element(leaf_sizes.begin(), leaf_sizes.end());
            int64_t mx = leaf_sizes.empty() ? 0 : *std::max_element(leaf_sizes.begin(), leaf_sizes.end());
            double mean = 0;
            for (auto s : leaf_sizes) mean += static_cast<double>(s);
            if (!leaf_sizes.empty()) mean /= leaf_sizes.size();
            std::cout << "Extracted " << num_centroids << " centroids, leaf sizes: min=" << mn
                      << " max=" << mx << " mean=" << std::fixed << std::setprecision(0) << mean << "\n";
        }
        const int64_t total_points = [&] {
            int64_t s = 0;
            for (auto v : leaf_sizes) s += v;
            return s;
        }();

        std::vector<float> centroid_sq;
        if (dist == "l2") {
            centroid_sq.assign(num_centroids, 0.f);
            for (size_t c = 0; c < num_centroids; c++) {
                double s = 0;
                for (size_t d = 0; d < data_dim; d++) {
                    double v = centroids[c * data_dim + d];
                    s += v * v;
                }
                centroid_sq[c] = static_cast<float>(s);
            }
        }

        std::map<uint32_t, std::vector<int64_t>> query_cmps_cache;
        auto get_query_cmps = [&](uint32_t leaves) -> const std::vector<int64_t>& {
            auto it = query_cmps_cache.find(leaves);
            if (it != query_cmps_cache.end()) return it->second;
            std::vector<int64_t> qc(query_num, 0);
            if (leaves >= num_centroids) {
                std::fill(qc.begin(), qc.end(), total_points);
            } else {
                #pragma omp parallel for schedule(dynamic, 64)
                for (size_t q_id = 0; q_id < query_num; q_id++) {
                    const float* q = queries.data() + q_id * query_dim;
                    std::vector<std::pair<float, uint32_t>> scored(num_centroids);
                    for (size_t c = 0; c < num_centroids; c++) {
                        const float* cen = centroids.data() + c * data_dim;
                        float ip = 0.f;
                        for (size_t d = 0; d < data_dim; d++) ip += q[d] * cen[d];
                        float key = (dist == "ip") ? -ip : (centroid_sq[c] - 2.0f * ip);
                        scored[c] = {key, static_cast<uint32_t>(c)};
                    }
                    std::partial_sort(scored.begin(), scored.begin() + leaves, scored.end());
                    int64_t s = 0;
                    for (uint32_t j = 0; j < leaves; j++) s += leaf_sizes[scored[j].second];
                    qc[q_id] = s;
                }
            }
            return query_cmps_cache.emplace(leaves, std::move(qc)).first->second;
        };

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            return 1;
        }
        out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops\tcmps\tneighbors\tnum_threads\n";

        std::ostringstream build_params_str;
        build_params_str << "num_leaves:" << num_leaves
                         << ", num_leaves_to_search:" << num_leaves_to_search
                         << ", anisotropic_threshold:" << anisotropic_text;

        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (const auto& [k, values] : k_spec) {
            total_searches += query_num * values.size() * thread_list.size();
            if (k > max_K) max_K = k;
        }
        size_t search_count = 0;

        std::vector<int64_t> all_ids(query_num * static_cast<size_t>(max_K), -1);

        std::cout << "Searching " << query_num << " queries across "
                  << k_spec.size() << " K groups and "
                  << thread_list.size() << " thread counts ("
                  << total_searches << " total searches)...\n";

        for (const auto& k_group : k_spec) {
            // clang's OpenMP cannot capture structured bindings, so unpack into locals.
            const uint32_t K = k_group.first;
            const std::vector<uint32_t>& leaves_values = k_group.second;
            for (uint32_t leaves : leaves_values) {
                std::ostringstream search_params_str;
                search_params_str << "leaves_to_search:" << leaves;

                const auto& query_cmps = get_query_cmps(leaves);

                for (int nthreads : thread_list) {
                    std::cout << "\nTesting K=" << K << ", leaves_to_search=" << leaves
                              << ", num_threads=" << nthreads << " ...\n";

                    bool search_failed = false;
                    std::string search_error;

                    auto group_start = std::chrono::high_resolution_clock::now();
                    #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1)
                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        const float* query = queries.data() + q_id * query_dim;
                        research_scann::DatapointPtr<float> q(nullptr, query, query_dim, query_dim);
                        research_scann::NNResultsVector res;

                        auto status = scann.Search(q, &res, static_cast<int>(K), -1, static_cast<int>(leaves));

                        if (!status.ok()) {
                            #pragma omp critical
                            {
                                search_failed = true;
                                search_error = status.ToString();
                            }
                            continue;
                        }

                        int64_t* dst = &all_ids[q_id * K];
                        size_t n = std::min<size_t>(res.size(), K);
                        for (size_t i = 0; i < n; i++) dst[i] = static_cast<int64_t>(res[i].first);
                        for (size_t i = n; i < K; i++) dst[i] = -1;
                    }
                    auto group_end = std::chrono::high_resolution_clock::now();

                    if (search_failed) {
                        std::cerr << "Error during search: " << search_error << "\n";
                        return 1;
                    }

                    double group_time_sec = std::chrono::duration<double>(group_end - group_start).count();

                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        const int64_t* indices = &all_ids[q_id * K];

                        out_file << build_params_str.str() << "\t"
                                 << search_params_str.str() << "\t"
                                 << K << "\t"
                                 << q_id << "\t"
                                 << "scann" << "\t"
                                 << std::fixed << std::setprecision(9) << group_time_sec << "\t"
                                 << leaves << "\t"
                                 << query_cmps[q_id] << "\t";

                        for (uint32_t i = 0; i < K; i++) {
                            if (i > 0) out_file << ",";
                            out_file << indices[i];
                        }
                        out_file << "\t" << nthreads << "\n";

                        search_count++;
                        if ((q_id + 1) % 100 == 0 || q_id == query_num - 1) {
                            std::cout << "  Processed " << (q_id + 1) << "/" << query_num
                                      << " queries (" << search_count << "/" << total_searches
                                      << " total)\r" << std::flush;
                        }
                    }
                    std::cout << std::endl;
                }
            }
        }

        std::cout << "\nDone! Results written to " << tsv_out << "\n";
        out_file.close();
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
