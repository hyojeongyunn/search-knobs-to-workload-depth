#include <omp.h>

#include <algorithm>
#include <boost/dynamic_bitset.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "efanna2e/distance.h"
#include "efanna2e/neighbor.h"
#include "efanna2e/parameters.h"
#include "efanna2e/util.h"
#include "index_bipartite.h"

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --sampled_query <sampled_query_file> --learn_base_nn <learn_base_nn_file>"
              << " --query <query_file> --tsv_out <output_file>"
              << " --M_sq <M_sq> --M_pjbp <M_pjbp> --L_pjpq <L_pjpq>"
              << " --L_search_spec \"K1:L1,L2,...;K2:L1,L2,...;...\""
              << " [--fused_data <fused_data_file>]\n";
    std::cerr << "Optional: --dist <l2/ip/cosine> (default: ip), --num_threads \"t1,t2,...\","
              << " --fused_data <fused_file>  (cdmg: built on fused data, searched on data)\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.bin --sampled_query sampled_query.bin --learn_base_nn learn_base_nn.bin"
              << " --query query.bin --tsv_out results.tsv"
              << " --M_sq 100 --M_pjbp 32 --L_pjpq 500"
              << " --L_search_spec \"10:100,200,400;100:500,1000,2000\""
              << " --fused_data fused_data.bin\n";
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
    std::string data_file, fused_data_file, sampled_query_file, learn_base_nn_file, query_file, tsv_out, spec_str;
    std::string dist = "ip";
    uint32_t M_sq = 0, M_pjbp = 0, L_pjpq = 0;
    std::string thread_spec = "1";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_file = argv[++i];
        else if (arg == "--fused_data" && i + 1 < argc) fused_data_file = argv[++i];
        else if (arg == "--sampled_query" && i + 1 < argc) sampled_query_file = argv[++i];
        else if (arg == "--learn_base_nn" && i + 1 < argc) learn_base_nn_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_file = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc) tsv_out = argv[++i];
        else if (arg == "--dist" && i + 1 < argc) dist = argv[++i];
        else if (arg == "--M_sq" && i + 1 < argc) M_sq = std::atoi(argv[++i]);
        else if (arg == "--M_pjbp" && i + 1 < argc) M_pjbp = std::atoi(argv[++i]);
        else if (arg == "--L_pjpq" && i + 1 < argc) L_pjpq = std::atoi(argv[++i]);
        else if (arg == "--num_threads" && i + 1 < argc) thread_spec = argv[++i];
        else if (arg == "--L_search_spec" && i + 1 < argc) spec_str = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || sampled_query_file.empty() || learn_base_nn_file.empty() ||
        query_file.empty() || tsv_out.empty() ||
        M_sq == 0 || M_pjbp == 0 || L_pjpq == 0 || spec_str.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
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

    const std::string& build_data_file = fused_data_file.empty() ? data_file : fused_data_file;

    try {
        uint32_t base_num, base_dim, sq_num, sq_dim;
        efanna2e::load_meta<float>(build_data_file.c_str(), base_num, base_dim);
        efanna2e::load_meta<float>(sampled_query_file.c_str(), sq_num, sq_dim);

        uint32_t q_pts, q_dim;
        efanna2e::load_meta<float>(query_file.c_str(), q_pts, q_dim);

        if (base_dim != sq_dim || base_dim != q_dim) {
            std::cerr << "Error: Dimension mismatch\n";
            return 1;
        }

        std::cout << "Build data (fused if provided): " << build_data_file
                  << " (" << base_num << " x " << base_dim << ")\n";
        std::cout << "Search data:                    " << data_file << "\n";
        std::cout << "Sampled query: " << sq_num << " x " << sq_dim << "\n";
        std::cout << "Query:         " << q_pts << " x " << q_dim << "\n";
        std::cout << "Parameters: M_sq=" << M_sq << ", M_pjbp=" << M_pjbp
                  << ", L_pjpq=" << L_pjpq << "\n";
        std::cout << "Thread list: ";
        for (size_t i = 0; i < thread_list.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << thread_list[i];
        }
        std::cout << "\n";
        std::cout << "K spec:\n";
        for (const auto& [k, values] : k_spec) {
            std::cout << "  K=" << k << " -> L_search: ";
            for (size_t i = 0; i < values.size(); i++) {
                if (i > 0) std::cout << ", ";
                std::cout << values[i];
            }
            std::cout << "\n";
        }

        efanna2e::Metric dist_metric = efanna2e::INNER_PRODUCT;
        if (dist == "l2") {
            dist_metric = efanna2e::L2;
            std::cout << "Using l2 as distance metric\n";
        } else if (dist == "ip") {
            dist_metric = efanna2e::INNER_PRODUCT;
            std::cout << "Using inner product as distance metric\n";
        } else if (dist == "cosine") {
            dist_metric = efanna2e::COSINE;
            std::cout << "Using cosine as distance metric\n";
        } else {
            std::cout << "Unknown distance type: " << dist << "\n";
            return -1;
        }

        std::cout << "Building index...\n";
        efanna2e::IndexBipartite index_bipartite(base_dim, base_num + sq_num, dist_metric, nullptr);

        efanna2e::Parameters parameters;
        parameters.Set<uint32_t>("M_sq", M_sq);
        parameters.Set<uint32_t>("M_pjbp", M_pjbp);
        parameters.Set<uint32_t>("L_pjpq", L_pjpq);
        uint32_t build_threads = omp_get_num_procs();
        parameters.Set<uint32_t>("num_threads", build_threads);

        index_bipartite.LoadLearnBaseKNN(learn_base_nn_file.c_str());

        float *build_data_bp = nullptr;
        efanna2e::load_data<float>(build_data_file.c_str(), base_num, base_dim, build_data_bp);
        float *build_data_sq = nullptr;

        omp_set_num_threads(build_threads);
        auto build_start = std::chrono::high_resolution_clock::now();
        index_bipartite.BuildRoarGraph(sq_num, build_data_sq, base_num, build_data_bp, parameters);
        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms (threads=" << build_threads << ")\n";

        // Aligned data used for search comes from the ORIGINAL (non-fused) file.
        std::cout << "Loading search data (aligned, original): " << data_file << "\n";
        index_bipartite.LoadSearchNeededData(data_file.c_str(), "");

        std::cout << "Loading queries...\n";
        float *query_data = nullptr;
        efanna2e::load_data<float>(query_file.c_str(), q_pts, q_dim, query_data);
        float *aligned_query_data = efanna2e::data_align(query_data, q_pts, q_dim);

        if (index_bipartite.need_normalize) {
            std::cout << "Normalizing query data\n";
            for (uint32_t i = 0; i < q_pts; i++) {
                efanna2e::normalize<float>(aligned_query_data + i * q_dim, q_dim);
            }
        }

        int max_threads = *std::max_element(thread_list.begin(), thread_list.end());
        parameters.Set<uint32_t>("num_threads", static_cast<uint32_t>(max_threads));
        // Pre-size the visited-list pool: growing it on demand takes a mutex inside the timed search.
        index_bipartite.InitVisitedListPool(static_cast<uint32_t>(max_threads));

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            return 1;
        }
        out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops\tcmps\tneighbors\tnum_threads\n";

        std::ostringstream build_params_str;
        build_params_str << "M_sq:" << M_sq << ", M_pjbp:" << M_pjbp << ", L_pjpq:" << L_pjpq;

        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (const auto& [k, values] : k_spec) {
            total_searches += q_pts * values.size() * thread_list.size();
            if (k > max_K) max_K = k;
        }
        size_t search_count = 0;

        // Rows are packed with the current K as the stride; striding by max_K caused TLB misses.
        std::vector<uint32_t> all_ids(q_pts * static_cast<size_t>(max_K), 0);
        std::vector<long>     all_hops(q_pts, 0), all_cmps(q_pts, 0);

        std::cout << "Searching " << q_pts << " queries across "
                  << k_spec.size() << " K groups and "
                  << thread_list.size() << " thread counts ("
                  << total_searches << " total searches)...\n";

        for (const auto& [K, L_values] : k_spec) {
            // Per-thread scratch: a slice of all_ids here would put a cold K-sized write in the timed region.
            std::vector<uint32_t> indices(K);
            std::vector<float>    distances(K);

            for (uint32_t L_search : L_values) {
                std::ostringstream search_params_str;
                search_params_str << "L_search:" << L_search;

                parameters.Set<uint32_t>("L_pq", L_search);

                for (int nthreads : thread_list) {
                    std::cout << "\nTesting K=" << K << ", L_search=" << L_search
                              << ", num_threads=" << nthreads << "...\n";

                    // group_time: wall-clock time of the whole parallel loop; QPS = #queries / group_time.
                    auto group_start = std::chrono::high_resolution_clock::now();
                    #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1) firstprivate(indices, distances)
                    for (size_t q_id = 0; q_id < q_pts; q_id++) {
                        float* query = aligned_query_data + q_id * q_dim;
                        size_t qid_arg = q_id;

                        auto ret_val = index_bipartite.SearchRoarGraph(query, K, qid_arg, parameters,
                                                                indices.data(), distances);

                        std::memcpy(&all_ids[q_id * K], indices.data(), K * sizeof(uint32_t));

                        all_cmps[q_id] = ret_val.first;
                        all_hops[q_id] = ret_val.second;
                    }
                    auto group_end = std::chrono::high_resolution_clock::now();

                    double group_time_sec = std::chrono::duration<double>(group_end - group_start).count();

                    for (size_t q_id = 0; q_id < q_pts; q_id++) {
                        const uint32_t* indices = &all_ids[q_id * K];

                        out_file << build_params_str.str() << "\t"
                                 << search_params_str.str() << "\t"
                                 << K << "\t"
                                 << q_id << "\t"
                                 << "cdmg" << "\t"
                                 << std::fixed << std::setprecision(9) << group_time_sec << "\t"
                                 << all_hops[q_id] << "\t"
                                 << all_cmps[q_id] << "\t";

                        for (uint32_t i = 0; i < K; i++) {
                            if (i > 0) out_file << ",";
                            out_file << indices[i];
                        }
                        out_file << "\t" << nthreads << "\n";

                        search_count++;
                        if ((q_id + 1) % 100 == 0 || q_id == q_pts - 1) {
                            std::cout << "  Processed " << (q_id + 1) << "/" << q_pts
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
        delete[] aligned_query_data;

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
