#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <iomanip>
#include "index.h"
#include "utils.h"
#include "index_factory.h"
#include "parameters.h"
#include "index_config.h"
#include "index_build_params.h"

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --query <query_file> --tsv_out <output_file>"
              << " --R <max_degree> --L_build <build_complexity> --alpha <alpha>"
              << " --L_search_spec \"K1:L1,L2,...;K2:L1,L2,...;...\""
              << " --dist <l2|ip>\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.bin --query query.bin --tsv_out results.tsv"
              << " --R 64 --L_build 100 --alpha 1.2"
              << " --L_search_spec \"10:100,200,400;100:500,1000,2000\" --dist ip\n";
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

int main(int argc, char** argv) {
    std::string data_file, query_file, tsv_out, spec_str;
    std::string dist = "ip";
    uint32_t R = 0, L_build = 0;
    float alpha = 0.0f;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_file = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc) tsv_out = argv[++i];
        else if (arg == "--R" && i + 1 < argc) R = std::atoi(argv[++i]);
        else if (arg == "--L_build" && i + 1 < argc) L_build = std::atoi(argv[++i]);
        else if (arg == "--alpha" && i + 1 < argc) alpha = std::atof(argv[++i]);
        else if (arg == "--dist" && i + 1 < argc) dist = argv[++i];
        else if (arg == "--L_search_spec" && i + 1 < argc) spec_str = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out.empty() ||
        R == 0 || L_build == 0 || alpha == 0.0f || spec_str.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }

    if (dist != "l2" && dist != "ip") {
        std::cerr << "Error: Invalid distance metric '" << dist << "'. Must be 'l2' or 'ip'\n";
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

    try {
        size_t data_num, data_dim;
        diskann::get_bin_metadata(data_file, data_num, data_dim);

        size_t query_num, query_dim;
        diskann::get_bin_metadata(query_file, query_num, query_dim);

        if (data_dim != query_dim) {
            std::cerr << "Error: Data dimension (" << data_dim
                      << ") != Query dimension (" << query_dim << ")\n";
            return 1;
        }

        std::cout << "Data: " << data_num << " points, " << data_dim << " dims\n";
        std::cout << "Query: " << query_num << " points, " << query_dim << " dims\n";
        std::cout << "Parameters: R=" << R << ", L_build=" << L_build
                  << ", alpha=" << alpha << ", dist=" << dist << "\n";
        std::cout << "K spec:\n";
        for (const auto& [k, values] : k_spec) {
            std::cout << "  K=" << k << " -> L_search: ";
            for (size_t i = 0; i < values.size(); i++) {
                if (i > 0) std::cout << ", ";
                std::cout << values[i];
            }
            std::cout << "\n";
        }

        diskann::Metric metric = (dist == "l2") ? diskann::Metric::L2
                                                : diskann::Metric::INNER_PRODUCT;

        auto index_build_params = diskann::IndexWriteParametersBuilder(L_build, R)
                                      .with_alpha(alpha)
                                      .with_saturate_graph(false)
                                      .with_num_threads(64)
                                      .build();

        auto config = diskann::IndexConfigBuilder()
                          .with_metric(metric)
                          .with_dimension(data_dim)
                          .with_max_points(data_num)
                          .with_data_load_store_strategy(diskann::DataStoreStrategy::MEMORY)
                          .with_graph_load_store_strategy(diskann::GraphStoreStrategy::MEMORY)
                          .with_data_type("float")
                          .with_tag_type("uint32")
                          .with_label_type("uint32")
                          .is_dynamic_index(false)
                          .is_enable_tags(false)
                          .is_pq_dist_build(false)
                          .is_use_opq(false)
                          .with_num_pq_chunks(0)
                          .with_index_write_params(index_build_params)
                          .build();

        auto index_factory = diskann::IndexFactory(config);
        auto index = index_factory.create_instance();

        auto filter_params = diskann::IndexFilterParamsBuilder()
                                 .with_save_path_prefix("temp_index")
                                 .build();

        std::cout << "Building index...\n";
        auto build_start = std::chrono::high_resolution_clock::now();
        index->build(data_file, data_num, filter_params);
        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms\n";

        std::cout << "Loading queries...\n";
        float* queries = nullptr;
        size_t npts_loaded, ndims_loaded, rounded_dim;
        diskann::load_aligned_bin<float>(query_file, queries, npts_loaded, ndims_loaded, rounded_dim);

        if (npts_loaded != query_num || ndims_loaded != query_dim) {
            std::cerr << "Error loading queries\n";
            return 1;
        }

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            return 1;
        }
        out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\ttime\thops\tcmps\tneighbors\n";

        std::ostringstream build_params_str;
        build_params_str << "R:" << R << ", L_build:" << L_build << ", alpha:" << alpha;

        size_t total_searches = 0;
        for (const auto& [k, values] : k_spec) total_searches += query_num * values.size();
        size_t search_count = 0;

        std::cout << "Searching " << query_num << " queries across "
                  << k_spec.size() << " K groups ("
                  << total_searches << " total searches)...\n";

        for (const auto& [K, L_values] : k_spec) {
            std::vector<uint32_t> indices(K);
            std::vector<float>    distances(K);

            for (uint32_t L_search : L_values) {
                std::cout << "\nTesting K=" << K << ", L_search=" << L_search << "...\n";
                std::ostringstream search_params_str;
                search_params_str << "L_search:" << L_search;

                for (size_t q_id = 0; q_id < query_num; q_id++) {
                    float* query = queries + q_id * query_dim;

                    auto search_start = std::chrono::high_resolution_clock::now();
                    auto [hops, cmps] = index->search_with_independent_beam(
                        query, (size_t) K, (uint32_t) L_search,
                        indices.data(), distances.data());
                    auto search_end = std::chrono::high_resolution_clock::now();

                    auto search_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(search_end - search_start);
                    double time_sec = search_duration.count() / 1e9;

                    out_file << build_params_str.str() << "\t"
                             << search_params_str.str() << "\t"
                             << K << "\t"
                             << q_id << "\t"
                             << "diskann(independent_beam)" << "\t"
                             << std::fixed << std::setprecision(9) << time_sec << "\t"
                             << hops << "\t"
                             << cmps << "\t";

                    for (uint32_t i = 0; i < K; i++) {
                        if (i > 0) out_file << ",";
                        out_file << indices[i];
                    }
                    out_file << "\n";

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

        std::cout << "\nDone! Results written to " << tsv_out << "\n";

        out_file.close();
        delete[] queries;

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
