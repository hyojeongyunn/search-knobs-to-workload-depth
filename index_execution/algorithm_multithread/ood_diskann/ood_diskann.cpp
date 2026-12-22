#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "index.h"
#include "utils.h"
#include "parameters.h"
#include "aux_utils.h"

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --query <eval_query_file>"
              << " --learn_query <learn_query_file>"
              << " --dist <l2|ip>"
              << " --tsv_out <output_file>"
              << " --R <max_degree> --L_build <build_complexity> --alpha <alpha>"
              << " --L_search_spec \"K1:L1,L2,...;K2:L1,L2,...;...\""
              << " --num_threads \"t1,t2,...\"\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.bin --query query.bin --learn_query learn_query.bin"
              << " --dist ip --tsv_out results.tsv"
              << " --R 64 --L_build 100 --alpha 1.2"
              << " --L_search_spec \"10:100,200,400;100:500,1000,2000\"\n";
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
    if (result.empty()) throw std::runtime_error("empty --L_search_spec");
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

int main(int argc, char** argv) {
    std::string data_file, query_file, learn_query_file, tsv_out, dist_str, spec_str;
    uint32_t R = 0, L_build = 0;
    float alpha = 0.0f;
    std::string thread_spec = "1";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_file = argv[++i];
        else if (arg == "--learn_query" && i + 1 < argc) learn_query_file = argv[++i];
        else if (arg == "--dist" && i + 1 < argc) dist_str = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc) tsv_out = argv[++i];
        else if (arg == "--R" && i + 1 < argc) R = std::atoi(argv[++i]);
        else if (arg == "--L_build" && i + 1 < argc) L_build = std::atoi(argv[++i]);
        else if (arg == "--alpha" && i + 1 < argc) alpha = std::atof(argv[++i]);
        else if (arg == "--L_search_spec" && i + 1 < argc) spec_str = argv[++i];
        else if (arg == "--num_threads" && i + 1 < argc) thread_spec = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || learn_query_file.empty() ||
        dist_str.empty() || tsv_out.empty() ||
        R == 0 || L_build == 0 || alpha == 0.0f || spec_str.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }

    diskann::Metric metric;
    if (dist_str == "ip" || dist_str == "mips") {
        metric = diskann::Metric::INNER_PRODUCT;
    } else if (dist_str == "l2") {
        metric = diskann::Metric::L2;
    } else {
        std::cerr << "Error: --dist must be one of {l2, ip}\n";
        return 1;
    }

    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> k_spec;
    try {
        k_spec = parse_k_spec(spec_str);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing --L_search_spec: " << e.what() << "\n";
        return 1;
    }

    std::vector<int> thread_list;
    try {
        thread_list = parse_thread_list(thread_spec);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing --num_threads: " << e.what() << "\n";
        return 1;
    }

    try {
        size_t data_num, data_dim;
        diskann::get_bin_metadata(data_file, data_num, data_dim);

        size_t eval_num_meta, eval_dim_meta;
        diskann::get_bin_metadata(query_file, eval_num_meta, eval_dim_meta);

        size_t learn_num_meta, learn_dim_meta;
        diskann::get_bin_metadata(learn_query_file, learn_num_meta, learn_dim_meta);

        if (data_dim != eval_dim_meta || data_dim != learn_dim_meta) {
            std::cerr << "Error: dimension mismatch (data=" << data_dim
                      << ", query=" << eval_dim_meta
                      << ", learn_query=" << learn_dim_meta << ")\n";
            return 1;
        }

        std::cout << "Data: " << data_num << " points, " << data_dim << " dims\n";
        std::cout << "Eval queries: " << eval_num_meta << "\n";
        std::cout << "Learn queries (embedded in graph): " << learn_num_meta << "\n";
        std::cout << "Parameters: R=" << R << ", L_build=" << L_build
                  << ", alpha=" << alpha << ", dist=" << dist_str << "\n";
        std::cout << "Thread list: ";
        for (size_t i = 0; i < thread_list.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << thread_list[i];
        }
        std::cout << "\n";
        std::cout << "K spec:\n";
        for (const auto& group : k_spec) {
            std::cout << "  K=" << group.first << " -> L_search: ";
            for (size_t i = 0; i < group.second.size(); i++) {
                if (i > 0) std::cout << ", ";
                std::cout << group.second[i];
            }
            std::cout << "\n";
        }

        const unsigned C_max_occlusion = 500;
        const unsigned build_num_threads = 64;
        const bool     saturate_graph = false;

        diskann::Parameters paras;
        paras.Set<unsigned>("L", L_build);
        paras.Set<unsigned>("R", R);
        paras.Set<unsigned>("C", C_max_occlusion);
        paras.Set<float>("alpha", alpha);
        paras.Set<bool>("saturate_graph", saturate_graph);
        paras.Set<unsigned>("num_rnds", 1);
        paras.Set<unsigned>("num_threads", build_num_threads);

        unsigned max_L_search = 0;
        for (const auto& group : k_spec) {
            for (uint32_t v : group.second) {
                if (v > max_L_search) max_L_search = v;
            }
        }
        diskann::Parameters search_paras;
        search_paras.Set<unsigned>("L", max_L_search);
        search_paras.Set<unsigned>("R", R);
        search_paras.Set<unsigned>("C", C_max_occlusion);
        search_paras.Set<float>("alpha", alpha);
        search_paras.Set<bool>("saturate_graph", saturate_graph);
        search_paras.Set<unsigned>("num_rnds", 1);
        search_paras.Set<unsigned>("num_threads", build_num_threads);

        std::cout << "Loading base data...\n";
        float* data_load = nullptr;
        size_t num_points, dim, aligned_dim;
        diskann::load_aligned_bin<float>(data_file, data_load, num_points, dim, aligned_dim);

        std::cout << "Loading learn queries (for graph embedding)...\n";
        float* learn_query_load = nullptr;
        size_t num_learn_queries, learn_dim, learn_aligned_dim;
        diskann::load_aligned_bin<float>(learn_query_file, learn_query_load,
                                         num_learn_queries, learn_dim, learn_aligned_dim);

        if (aligned_dim != learn_aligned_dim) {
            std::cerr << "Error: aligned_dim mismatch between data and learn queries\n";
            return 1;
        }

        using TagT = uint32_t;
        const bool dynamic_index = true;
        const bool enable_tags = true;
        const bool support_eager_delete = false;
        const bool concurrent_consolidate = false;
        const bool queries_present = true;

        diskann::Index<float, TagT> index(
            metric, dim, num_points + num_learn_queries, dynamic_index,
            paras, search_paras, enable_tags, support_eager_delete,
            concurrent_consolidate, queries_present);

        std::vector<TagT> tags(num_points + num_learn_queries);
        std::iota(tags.begin(), tags.end(), 0);

        std::cout << "Building index (with embedded learn queries)...\n";
        auto build_start = std::chrono::high_resolution_clock::now();
        index.build(data_load, num_points, paras, tags,
                    learn_query_load, num_learn_queries);
        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms\n";

        std::cout << "Loading evaluation queries...\n";
        float* queries = nullptr;
        size_t query_num, query_dim, query_aligned_dim;
        diskann::load_aligned_bin<float>(query_file, queries, query_num, query_dim, query_aligned_dim);

        if (query_aligned_dim != aligned_dim) {
            std::cerr << "Error: aligned_dim mismatch between data and eval queries\n";
            return 1;
        }

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            return 1;
        }
        out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops\tcmps\tneighbors\tnum_threads\n";

        std::ostringstream build_params_str;
        build_params_str << "R:" << R << ", L_build:" << L_build << ", alpha:" << alpha;

        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (const auto& group : k_spec) {
            total_searches += query_num * group.second.size() * thread_list.size();
            if (group.first > max_K) max_K = group.first;
        }
        size_t search_count = 0;

        // Rows are packed with the current K as the stride; striding by max_K caused TLB misses.
        std::vector<uint32_t> all_ids(query_num * static_cast<size_t>(max_K), 0);
        std::vector<long>     all_hops(query_num, 0), all_cmps(query_num, 0);

        std::cout << "Searching " << query_num << " queries across "
                  << k_spec.size() << " K groups and "
                  << thread_list.size() << " thread counts ("
                  << total_searches << " total searches)...\n";

        for (const auto& group : k_spec) {
            uint32_t K = group.first;
            const std::vector<uint32_t>& L_values = group.second;
            // Per-thread scratch: a slice of all_ids here would put a cold K-sized write in the timed region.
            std::vector<uint32_t> indices(K);
            std::vector<float> distances(K);

            for (uint32_t L_search : L_values) {
                std::ostringstream search_params_str;
                search_params_str << "L_search:" << L_search;

                for (int nthreads : thread_list) {
                    std::cout << "\nTesting K=" << K << ", L_search=" << L_search
                              << ", num_threads=" << nthreads << "...\n";

                    // group_time: wall-clock time of the whole parallel loop; QPS = #queries / group_time.
                    auto group_start = std::chrono::high_resolution_clock::now();
                    #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1) firstprivate(indices, distances)
                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        float* query = queries + q_id * query_aligned_dim;

                        auto retval = index.search(query, (size_t) K, (unsigned) L_search,
                                               indices.data(), distances.data());

                        std::memcpy(&all_ids[q_id * K], indices.data(), K * sizeof(uint32_t));

                        all_hops[q_id] = retval.first;
                        all_cmps[q_id] = retval.second;
                    }
                    auto group_end = std::chrono::high_resolution_clock::now();

                    double group_time_sec = std::chrono::duration<double>(group_end - group_start).count();

                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        const uint32_t* indices = &all_ids[q_id * K];

                        out_file << build_params_str.str() << "\t"
                                 << search_params_str.str() << "\t"
                                 << K << "\t"
                                 << q_id << "\t"
                                 << "ood_diskann" << "\t"
                                 << std::fixed << std::setprecision(9) << group_time_sec << "\t"
                                 << all_hops[q_id] << "\t"
                                 << all_cmps[q_id] << "\t";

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
        diskann::aligned_free(queries);
        diskann::aligned_free(data_load);
        diskann::aligned_free(learn_query_load);

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
