#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <Eigen/Dense>

#include "lorann.h"

void print_usage(const char *program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --query <query_file> --tsv_out <output_file>"
              << " --n_clusters <n_clusters> --global_dim <global_dim>"
              << " --rank <rank> --train_size <train_size>"
              << " --clusters_to_search_spec \"K1:c1,c2,...;K2:c1,c2,...;...\""
              << " --dist <l2|ip>"
              << " [--learn_queries <learn_query_file>]"
              << " [--approximate <0|1>]\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.fbin --query query.fbin --tsv_out results.tsv"
              << " --n_clusters 256 --global_dim 128 --rank 24 --train_size 5"
              << " --clusters_to_search_spec \"10:4,8,16;100:16,32,64\" --dist ip"
              << " --learn_queries learn.fbin\n";
}

static std::vector<std::pair<uint32_t, std::vector<int>>>
parse_k_spec(const std::string &spec) {
    std::vector<std::pair<uint32_t, std::vector<int>>> result;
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
        std::vector<int> values;
        std::stringstream vs(group.substr(colon + 1));
        std::string v;
        while (std::getline(vs, v, ',')) {
            if (v.empty()) continue;
            int val = std::atoi(v.c_str());
            if (val <= 0) throw std::runtime_error("value must be > 0 in spec group: " + group);
            values.push_back(val);
        }
        if (values.empty()) {
            throw std::runtime_error("empty value list for K=" + std::to_string(k));
        }
        result.push_back({k, values});
    }
    if (result.empty()) throw std::runtime_error("empty --clusters_to_search_spec");
    return result;
}

bool read_bin_metadata(const std::string &filename, size_t &num_points, size_t &dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file: " << filename << "\n";
        return false;
    }

    uint32_t npts, ndim;
    file.read(reinterpret_cast<char *>(&npts), sizeof(uint32_t));
    file.read(reinterpret_cast<char *>(&ndim), sizeof(uint32_t));

    if (!file.good()) {
        std::cerr << "Error: Cannot read metadata from: " << filename << "\n";
        return false;
    }

    num_points = npts;
    dim = ndim;
    return true;
}

bool load_bin_data(const std::string &filename, float *data, size_t num_points, size_t dim) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file: " << filename << "\n";
        return false;
    }

    file.seekg(2 * sizeof(uint32_t), std::ios::beg);
    file.read(reinterpret_cast<char *>(data), num_points * dim * sizeof(float));

    if (!file.good()) {
        std::cerr << "Error: Cannot read data from: " << filename << "\n";
        return false;
    }

    return true;
}

int main(int argc, char **argv) {
    std::string data_file, query_file, learn_query_file, tsv_out, spec_str;
    std::string dist = "ip";
    int n_clusters = 0;
    int global_dim = -1;
    int rank = 24;
    int train_size = 5;
    bool approximate = true;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc)
            data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc)
            query_file = argv[++i];
        else if (arg == "--learn_queries" && i + 1 < argc)
            learn_query_file = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc)
            tsv_out = argv[++i];
        else if (arg == "--n_clusters" && i + 1 < argc)
            n_clusters = std::atoi(argv[++i]);
        else if (arg == "--global_dim" && i + 1 < argc)
            global_dim = std::atoi(argv[++i]);
        else if (arg == "--rank" && i + 1 < argc)
            rank = std::atoi(argv[++i]);
        else if (arg == "--train_size" && i + 1 < argc)
            train_size = std::atoi(argv[++i]);
        else if (arg == "--approximate" && i + 1 < argc)
            approximate = std::atoi(argv[++i]) != 0;
        else if (arg == "--dist" && i + 1 < argc)
            dist = argv[++i];
        else if (arg == "--clusters_to_search_spec" && i + 1 < argc)
            spec_str = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out.empty() ||
        n_clusters == 0 || spec_str.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }

    if (dist != "l2" && dist != "ip") {
        std::cerr << "Error: Invalid distance metric '" << dist << "'. Must be 'l2' or 'ip'\n";
        print_usage(argv[0]);
        return 1;
    }

    std::vector<std::pair<uint32_t, std::vector<int>>> k_spec;
    try {
        k_spec = parse_k_spec(spec_str);
    } catch (const std::exception &e) {
        std::cerr << "Error parsing --clusters_to_search_spec: " << e.what() << "\n";
        return 1;
    }

    try {
        size_t data_num, data_dim;
        if (!read_bin_metadata(data_file, data_num, data_dim)) return 1;

        size_t query_num, query_dim;
        if (!read_bin_metadata(query_file, query_num, query_dim)) return 1;

        if (data_dim != query_dim) {
            std::cerr << "Error: Data dimension (" << data_dim << ") != Query dimension ("
                      << query_dim << ")\n";
            return 1;
        }

        std::cout << "Data: " << data_num << " points, " << data_dim << " dims\n";
        std::cout << "Query: " << query_num << " points, " << query_dim << " dims\n";
        std::cout << "Parameters: n_clusters=" << n_clusters << ", global_dim=" << global_dim
                  << ", rank=" << rank << ", train_size=" << train_size
                  << ", dist=" << dist << "\n";
        std::cout << "K spec:\n";
        for (const auto& [k, values] : k_spec) {
            std::cout << "  K=" << k << " -> clusters_to_search: ";
            for (size_t i = 0; i < values.size(); i++) {
                if (i > 0) std::cout << ", ";
                std::cout << values[i];
            }
            std::cout << "\n";
        }

        std::cout << "Loading data...\n";
        std::vector<float> data(data_num * data_dim);
        if (!load_bin_data(data_file, data.data(), data_num, data_dim)) return 1;

        std::vector<float> learn_queries;
        size_t learn_num = data_num;
        size_t learn_dim = data_dim;
        const float *learn_ptr = data.data();

        if (!learn_query_file.empty()) {
            if (!read_bin_metadata(learn_query_file, learn_num, learn_dim)) return 1;
            if (learn_dim != data_dim) {
                std::cerr << "Error: Learn query dimension (" << learn_dim
                          << ") != Data dimension (" << data_dim << ")\n";
                return 1;
            }
            std::cout << "Loading learn queries: " << learn_num << " points, " << learn_dim
                      << " dims\n";
            learn_queries.resize(learn_num * learn_dim);
            if (!load_bin_data(learn_query_file, learn_queries.data(), learn_num, learn_dim))
                return 1;
            learn_ptr = learn_queries.data();
        } else {
            std::cout << "No --learn_queries provided, using data as learn queries.\n";
        }

        std::cout << "Building LoRANN index...\n";
        auto build_start = std::chrono::high_resolution_clock::now();

        Lorann::Distance lorann_dist = (dist == "l2") ? Lorann::L2 : Lorann::IP;

        auto index = std::make_unique<Lorann::LorannFP<float>>(
            data.data(), static_cast<int>(data_num), static_cast<int>(data_dim), n_clusters,
            global_dim, rank, train_size, lorann_dist, false /* balanced */, false /* copy */);

        int build_threads = omp_get_num_procs();
        index->build(learn_ptr, static_cast<int>(learn_num), approximate, true /* verbose */,
                     build_threads);

        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time =
            std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms\n";

        const Eigen::VectorXi &cluster_sizes = index->get_cluster_sizes();
        const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> &centroid_mat =
            index->get_centroid_mat();
        const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> &global_transform =
            index->get_global_transform();
        const Eigen::VectorXf &global_centroid_norms = index->get_global_centroid_norms();
        int actual_global_dim = index->get_global_dim();
        int actual_dim = index->get_dim();
        int actual_n_clusters = index->get_n_clusters();

        std::cout << "Cluster sizes: min=" << cluster_sizes.minCoeff()
                  << " max=" << cluster_sizes.maxCoeff()
                  << " mean=" << cluster_sizes.cast<float>().mean() << "\n";

        std::cout << "Loading queries...\n";
        std::vector<float> queries(query_num * query_dim);
        if (!load_bin_data(query_file, queries.data(), query_num, query_dim)) return 1;

        Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            query_mat(queries.data(), query_num, query_dim);

        Eigen::MatrixXf query_centroid_scores;
        if (actual_global_dim < actual_dim) {
            Eigen::MatrixXf Q_reduced = query_mat * global_transform;
            if (dist == "l2") {
                query_centroid_scores = -2.0f * Q_reduced * centroid_mat.transpose();
                query_centroid_scores.rowwise() += global_centroid_norms.transpose();
            } else {
                query_centroid_scores = -Q_reduced * centroid_mat.transpose();
            }
        } else {
            if (dist == "l2") {
                query_centroid_scores = -2.0f * query_mat * centroid_mat.transpose();
                query_centroid_scores.rowwise() += global_centroid_norms.transpose();
            } else {
                query_centroid_scores = -query_mat * centroid_mat.transpose();
            }
        }
        std::cout << "Pre-computed query-centroid scores.\n";

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            return 1;
        }
        out_file
            << "build_params\tsearch_params\tK\tq_id\talgorithm\ttime\thops\tcmps\tneighbors\n";

        std::ostringstream build_params_str;
        build_params_str << "n_clusters:" << n_clusters << ",global_dim:" << global_dim
                         << ",rank:" << rank << ",train_size:" << train_size;

        size_t total_searches = 0;
        for (const auto& [k, values] : k_spec) total_searches += query_num * values.size();
        size_t search_count = 0;

        std::cout << "Searching " << query_num << " queries across "
                  << k_spec.size() << " K groups ("
                  << total_searches << " total searches)...\n";

        auto compute_query_cmps = [&](int cts) -> std::vector<int64_t> {
            std::vector<int64_t> q_cmps(query_num);
            if (cts >= actual_n_clusters) {
                int64_t total = cluster_sizes.cast<int64_t>().sum();
                std::fill(q_cmps.begin(), q_cmps.end(), total);
            } else {
                std::vector<int> idx_buf(actual_n_clusters);
                for (size_t q = 0; q < query_num; q++) {
                    std::iota(idx_buf.begin(), idx_buf.end(), 0);
                    std::nth_element(idx_buf.begin(), idx_buf.begin() + cts, idx_buf.end(),
                                     [&](int a, int b) {
                                         return query_centroid_scores(q, a) <
                                                query_centroid_scores(q, b);
                                     });
                    int64_t cmps = 0;
                    for (int j = 0; j < cts; j++) {
                        cmps += cluster_sizes[idx_buf[j]];
                    }
                    q_cmps[q] = cmps;
                }
            }
            return q_cmps;
        };

        for (const auto& [K, cts_values] : k_spec) {
            std::vector<int>            indices(K);
            std::vector<lorann_dist_t>  distances(K);

            for (int cts : cts_values) {
                std::cout << "\nTesting K=" << K << ", clusters_to_search=" << cts << "...\n";

                std::ostringstream search_params_str;
                search_params_str << "clusters_to_search:" << cts;

                std::vector<int64_t> query_cmps = compute_query_cmps(cts);

                for (size_t q_id = 0; q_id < query_num; q_id++) {
                    float *query = queries.data() + q_id * query_dim;

                    auto search_start = std::chrono::high_resolution_clock::now();
                    index->search(query, static_cast<int>(K), cts, 0, indices.data(),
                                  distances.data());
                    auto search_end = std::chrono::high_resolution_clock::now();

                    auto search_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        search_end - search_start);
                    double time_sec = search_duration.count() / 1e9;

                    out_file << build_params_str.str() << "\t" << search_params_str.str() << "\t"
                             << K << "\t" << q_id << "\t"
                             << "lorann"
                             << "\t" << std::fixed << std::setprecision(9) << time_sec << "\t"
                             << cts << "\t" << query_cmps[q_id] << "\t";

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
        return 0;

    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
