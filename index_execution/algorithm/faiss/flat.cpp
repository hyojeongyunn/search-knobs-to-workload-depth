#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <iomanip>
#include <cstring>
#include <faiss/IndexFlat.h>

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --query <query_file> --tsv_out <output_file>"
              << " --K_spec \"K1;K2;K3;...\" --dist <l2|ip>\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.bin --query query.bin --tsv_out results.tsv"
              << " --K_spec \"10;100;1000\" --dist ip\n";
}

static std::vector<uint32_t> parse_k_spec(const std::string& spec) {
    std::vector<uint32_t> result;
    std::stringstream ss(spec);
    std::string token;
    while (std::getline(ss, token, ';')) {
        if (token.empty()) continue;
        uint32_t k = static_cast<uint32_t>(std::atoi(token.c_str()));
        if (k == 0) throw std::runtime_error("K must be > 0 in spec: '" + token + "'");
        result.push_back(k);
    }
    if (result.empty()) throw std::runtime_error("empty --K_spec");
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

int main(int argc, char** argv) {
    std::string data_file, query_file, tsv_out, spec_str;
    std::string dist = "ip";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_file = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc) tsv_out = argv[++i];
        else if (arg == "--K_spec" && i + 1 < argc) spec_str = argv[++i];
        else if (arg == "--dist" && i + 1 < argc) dist = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out.empty() || spec_str.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }

    if (dist != "l2" && dist != "ip") {
        std::cerr << "Error: Invalid distance metric '" << dist << "'. Must be 'l2' or 'ip'\n";
        print_usage(argv[0]);
        return 1;
    }

    std::vector<uint32_t> k_spec;
    try {
        k_spec = parse_k_spec(spec_str);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing --K_spec: " << e.what() << "\n";
        return 1;
    }

    try {
        size_t data_num, data_dim;
        if (!read_bin_metadata(data_file, data_num, data_dim)) {
            return 1;
        }

        size_t query_num, query_dim;
        if (!read_bin_metadata(query_file, query_num, query_dim)) {
            return 1;
        }

        if (data_dim != query_dim) {
            std::cerr << "Error: Data dimension (" << data_dim
                      << ") != Query dimension (" << query_dim << ")\n";
            return 1;
        }

        std::cout << "Data: " << data_num << " points, " << data_dim << " dims\n";
        std::cout << "Query: " << query_num << " points, " << query_dim << " dims\n";
        std::cout << "Parameters: dist=" << dist << "\n";
        std::cout << "Algorithm: Flat (brute-force exhaustive search)\n";
        std::cout << "K spec: ";
        for (size_t i = 0; i < k_spec.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << k_spec[i];
        }
        std::cout << "\n";

        std::cout << "Loading data...\n";
        std::vector<float> data(data_num * data_dim);
        if (!load_bin_data(data_file, data.data(), data_num, data_dim)) {
            return 1;
        }

        std::cout << "Building index...\n";
        auto build_start = std::chrono::high_resolution_clock::now();

        faiss::IndexFlat* index;
        if (dist == "l2") {
            index = new faiss::IndexFlatL2(data_dim);
        } else {
            index = new faiss::IndexFlatIP(data_dim);
        }
        index->add(data_num, data.data());

        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms\n";

        std::cout << "Loading queries...\n";
        std::vector<float> queries(query_num * query_dim);
        if (!load_bin_data(query_file, queries.data(), query_num, query_dim)) {
            return 1;
        }

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            return 1;
        }

        out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\ttime\thops\tcmps\tneighbors\n";

        std::string build_params_str = "flat";
        std::string search_params_str = "exhaustive";

        size_t total_searches = 0;
        for (uint32_t k : k_spec) { (void)k; total_searches += query_num; }
        size_t search_count = 0;

        std::cout << "Searching " << query_num << " queries across "
                  << k_spec.size() << " K values ("
                  << total_searches << " total searches)...\n";

        for (uint32_t K : k_spec) {
            std::cout << "\nTesting K=" << K << "...\n";

            std::vector<faiss::idx_t> indices(K);
            std::vector<float> distances(K);

            for (size_t q_id = 0; q_id < query_num; q_id++) {
                float* query = queries.data() + q_id * query_dim;

                auto search_start = std::chrono::high_resolution_clock::now();
                index->search(1, query, K, distances.data(), indices.data());
                auto search_end = std::chrono::high_resolution_clock::now();

                auto search_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(search_end - search_start);
                double time_sec = search_duration.count() / 1e9;

                // For flat index: hops=1 (single "list"), cmps=data_num (all points checked).
                size_t hops = 1;
                size_t cmps = data_num;

                out_file << build_params_str << "\t"
                         << search_params_str << "\t"
                         << K << "\t"
                         << q_id << "\t"
                         << "faiss_flat" << "\t"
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

        std::cout << "\nDone! Results written to " << tsv_out << "\n";

        out_file.close();
        delete index;

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
