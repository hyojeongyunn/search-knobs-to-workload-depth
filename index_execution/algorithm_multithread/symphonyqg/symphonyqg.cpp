#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <iomanip>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <omp.h>

#include "common.hpp"
#include "qg/qg.hpp"
#include "qg/qg_builder.hpp"
#include "utils/io.hpp"

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --query <query_file> --tsv_out <output_file>"
              << " --R <degree> --L_build <ef_build> --num_iter <iters>"
              << " --L_search_spec \"K1:L1,L2,...;K2:L1,L2,...;...\""
              << " --num_threads \"t1,t2,...\"\n";
    std::cerr << "\nNotes:\n";
    std::cerr << "  - --R must be a multiple of 32 (SymphonyQG FastScan batch size).\n";
    std::cerr << "  - Distance metric is L2 (SymphonyQG only supports L2).\n";
    std::cerr << "  - --num_iter must be >= 2 (refine happens on the last iter).\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.bin --query query.bin --tsv_out results.tsv"
              << " --R 64 --L_build 400 --num_iter 3"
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
    std::string data_file, query_file, tsv_out, spec_str;
    uint32_t R = 0, L_build = 0, num_iter = 0;
    std::string thread_spec = "1";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_file = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc) tsv_out = argv[++i];
        else if (arg == "--R" && i + 1 < argc) R = std::atoi(argv[++i]);
        else if (arg == "--L_build" && i + 1 < argc) L_build = std::atoi(argv[++i]);
        else if (arg == "--num_iter" && i + 1 < argc) num_iter = std::atoi(argv[++i]);
        else if (arg == "--L_search_spec" && i + 1 < argc) spec_str = argv[++i];
        else if (arg == "--num_threads" && i + 1 < argc) thread_spec = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out.empty() ||
        R == 0 || L_build == 0 || num_iter == 0 || spec_str.empty()) {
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

    try {
        using RowMat = symqg::RowMatrix<float>;
        RowMat data;
        symqg::load_bin<float, RowMat>(data_file.c_str(), data);
        const size_t data_num = static_cast<size_t>(data.rows());
        const size_t data_dim = static_cast<size_t>(data.cols());

        RowMat queries;
        symqg::load_bin<float, RowMat>(query_file.c_str(), queries);
        const size_t query_num = static_cast<size_t>(queries.rows());
        const size_t query_dim = static_cast<size_t>(queries.cols());

        if (data_dim != query_dim) {
            std::cerr << "Error: Data dimension (" << data_dim
                      << ") != Query dimension (" << query_dim << ")\n";
            return 1;
        }

        std::cout << "Data: " << data_num << " points, " << data_dim << " dims\n";
        std::cout << "Query: " << query_num << " points, " << query_dim << " dims\n";
        std::cout << "Parameters: R=" << R << ", L_build=" << L_build
                  << ", num_iter=" << num_iter << "\n";
        std::cout << "K spec:\n";
        for (const auto& [k, values] : k_spec) {
            std::cout << "  K=" << k << " -> L_search: ";
            for (size_t i = 0; i < values.size(); i++) {
                if (i > 0) std::cout << ", ";
                std::cout << values[i];
            }
            std::cout << "\n";
        }
        std::cout << "Thread list: ";
        for (size_t i = 0; i < thread_list.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << thread_list[i];
        }
        std::cout << "\n";

        symqg::QuantizedGraph qg(data_num, R, data_dim);
        symqg::QGBuilder builder(qg, L_build, data.data(), 64);

        std::cout << "Building index...\n";
        auto build_start = std::chrono::high_resolution_clock::now();
        builder.build(num_iter);
        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms\n";

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            return 1;
        }
        out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops\tcmps\tneighbors\tnum_threads\n";

        std::ostringstream build_params_str;
        build_params_str << "R:" << R << ", L_build:" << L_build << ", num_iter:" << num_iter;

        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (const auto& [k, values] : k_spec) {
            total_searches += query_num * values.size() * thread_list.size();
            if (k > max_K) max_K = k;
        }
        size_t search_count = 0;
        const int max_threads = *std::max_element(thread_list.begin(), thread_list.end());

        std::vector<uint32_t> all_ids(query_num * static_cast<size_t>(max_K), 0);
        std::vector<size_t> all_hops(query_num, 0), all_cmps(query_num, 0);

        std::cout << "Searching " << query_num << " queries across "
                  << k_spec.size() << " K groups and "
                  << thread_list.size() << " thread counts ("
                  << total_searches << " total searches)...\n";

        for (const auto& [K, L_values] : k_spec) {
            std::vector<uint32_t> indices(K);

            for (uint32_t L_search : L_values) {
                qg.set_ef(L_search, static_cast<size_t>(max_threads));

                std::ostringstream search_params_str;
                search_params_str << "L_search:" << L_search;

                for (int nthreads : thread_list) {
                    std::cout << "\nTesting K=" << K << ", L_search=" << L_search
                              << ", num_threads=" << nthreads << "...\n";

                    auto group_start = std::chrono::high_resolution_clock::now();
                    #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1) firstprivate(indices)
                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        const float* query = queries.data() + q_id * query_dim;
                        const size_t tid = static_cast<size_t>(omp_get_thread_num());

                        qg.search(query, K, indices.data(), tid);

                        std::memcpy(&all_ids[q_id * K], indices.data(), K * sizeof(uint32_t));
                    }
                    auto group_end = std::chrono::high_resolution_clock::now();

                    double group_time_sec = std::chrono::duration<double>(group_end - group_start).count();

                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        const uint32_t* indices = &all_ids[q_id * K];

                        out_file << build_params_str.str() << "\t"
                                 << search_params_str.str() << "\t"
                                 << K << "\t"
                                 << q_id << "\t"
                                 << "symphonyqg" << "\t"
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
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
