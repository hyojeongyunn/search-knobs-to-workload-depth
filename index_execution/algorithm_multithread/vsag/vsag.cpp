#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <vsag/vsag.h>

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --query <query_file> --tsv_out <output_file>"
              << " --max_degree <max_degree> --ef_construction <build_complexity>"
              << " --alpha <alpha>"
              << " --ef_search_spec \"K1:ef1,ef2,...;K2:ef1,ef2,...;...\""
              << " [--dist <l2|ip>]"
              << " [--num_threads \"t1,t2,...\"]\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.bin --query query.bin --tsv_out results.tsv"
              << " --max_degree 32 --ef_construction 200 --alpha 1.2"
              << " --ef_search_spec \"10:100,200,400;100:500,1000,2000\" --dist ip\n";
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
    if (result.empty()) throw std::runtime_error("empty --ef_search_spec");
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

bool get_bin_metadata(const std::string& file_path, size_t& num_points, size_t& dim) {
    std::ifstream input(file_path, std::ios::binary);
    if (!input.is_open()) return false;
    uint32_t npts, ndims;
    input.read(reinterpret_cast<char*>(&npts), sizeof(uint32_t));
    input.read(reinterpret_cast<char*>(&ndims), sizeof(uint32_t));
    input.close();
    num_points = npts;
    dim = ndims;
    return true;
}

float* load_bin_data(const std::string& file_path, size_t num_points, size_t dim) {
    std::ifstream input(file_path, std::ios::binary);
    if (!input.is_open()) return nullptr;
    input.seekg(8, std::ios::beg);
    float* data = new float[num_points * dim];
    input.read(reinterpret_cast<char*>(data), num_points * dim * sizeof(float));
    input.close();
    return data;
}

static uint64_t extract_json_uint(const std::string& json, const std::string& key) {
    std::string needle = "\"" + key + "\":";
    auto pos = json.find(needle);
    if (pos == std::string::npos) return 0;
    pos += needle.size();
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
    uint64_t value = 0;
    bool any = false;
    while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') {
        value = value * 10 + static_cast<uint64_t>(json[pos] - '0');
        ++pos;
        any = true;
    }
    return any ? value : 0;
}

int main(int argc, char** argv) {
    std::string data_file, query_file, tsv_out, spec_str;
    std::string dist = "ip";
    uint32_t max_degree = 0, ef_construction = 0;
    float alpha = 0.0f;
    std::string thread_spec = "1";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_file = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc) tsv_out = argv[++i];
        else if (arg == "--max_degree" && i + 1 < argc) max_degree = std::atoi(argv[++i]);
        else if (arg == "--ef_construction" && i + 1 < argc) ef_construction = std::atoi(argv[++i]);
        else if (arg == "--alpha" && i + 1 < argc) alpha = std::atof(argv[++i]);
        else if (arg == "--dist" && i + 1 < argc) dist = argv[++i];
        else if (arg == "--ef_search_spec" && i + 1 < argc) spec_str = argv[++i];
        else if (arg == "--num_threads" && i + 1 < argc) thread_spec = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out.empty() ||
        max_degree == 0 || ef_construction == 0 || alpha == 0.0f || spec_str.empty()) {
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
        std::cerr << "Error parsing --ef_search_spec: " << e.what() << "\n";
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
        if (!get_bin_metadata(data_file, data_num, data_dim)) {
            std::cerr << "Error: Cannot read data file: " << data_file << "\n";
            return 1;
        }

        size_t query_num, query_dim;
        if (!get_bin_metadata(query_file, query_num, query_dim)) {
            std::cerr << "Error: Cannot read query file: " << query_file << "\n";
            return 1;
        }

        if (data_dim != query_dim) {
            std::cerr << "Error: Data dimension (" << data_dim
                      << ") != Query dimension (" << query_dim << ")\n";
            return 1;
        }

        std::cout << "Data: " << data_num << " points, " << data_dim << " dims\n";
        std::cout << "Query: " << query_num << " points, " << query_dim << " dims\n";
        std::cout << "Parameters: max_degree=" << max_degree
                  << ", ef_construction=" << ef_construction
                  << ", alpha=" << alpha
                  << ", dist=" << dist << "\n";
        std::cout << "Thread list: ";
        for (size_t i = 0; i < thread_list.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << thread_list[i];
        }
        std::cout << "\n";
        std::cout << "K spec:\n";
        for (const auto& group : k_spec) {
            std::cout << "  K=" << group.first << " -> ef_search: ";
            for (size_t i = 0; i < group.second.size(); i++) {
                if (i > 0) std::cout << ", ";
                std::cout << group.second[i];
            }
            std::cout << "\n";
        }

        std::cout << "Loading data...\n";
        float* data = load_bin_data(data_file, data_num, data_dim);
        if (!data) {
            std::cerr << "Error: Failed to load data\n";
            return 1;
        }

        vsag::init();
        vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), nullptr);
        vsag::Engine engine(&resource);
        vsag::Options::Instance().set_block_size_limit(2 * 1024 * 1024);

        std::ostringstream build_params;
        build_params << R"({
    "dtype": "float32",
    "metric_type": ")" << dist << R"(",
    "dim": )" << data_dim << R"(,
    "index_param": {
        "base_quantization_type": "sq8_uniform",
        "use_reorder": false,
        "max_degree": )" << max_degree << R"(,
        "ef_construction": )" << ef_construction << R"(,
        "alpha": )" << alpha << R"(,
        "build_thread_count": 32
    }
})";

        auto create_result = engine.CreateIndex("hgraph", build_params.str());
        if (!create_result.has_value()) {
            std::cerr << "Error: Failed to create HGraph index: "
                      << create_result.error().message << "\n";
            delete[] data;
            return 1;
        }
        auto index = create_result.value();

        std::vector<int64_t> ids(data_num);
        for (size_t i = 0; i < data_num; i++) {
            ids[i] = static_cast<int64_t>(i);
        }
        auto base = vsag::Dataset::Make();
        base->NumElements(static_cast<int64_t>(data_num))
            ->Dim(static_cast<int64_t>(data_dim))
            ->Ids(ids.data())
            ->Float32Vectors(data)
            ->Owner(false);

        std::cout << "Building index...\n";
        auto build_start = std::chrono::high_resolution_clock::now();
        auto build_result = index->Build(base);
        auto build_end = std::chrono::high_resolution_clock::now();
        if (!build_result.has_value()) {
            std::cerr << "Error: Failed to build HGraph index: "
                      << build_result.error().message << "\n";
            delete[] data;
            return 1;
        }
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms ("
                  << index->GetNumElements() << " elements)\n";

        std::cout << "Loading queries...\n";
        float* queries = load_bin_data(query_file, query_num, query_dim);
        if (!queries) {
            std::cerr << "Error: Failed to load queries\n";
            delete[] data;
            return 1;
        }

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            delete[] data;
            delete[] queries;
            return 1;
        }
        out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops\tcmps\tneighbors\tnum_threads\n";

        std::ostringstream build_params_str;
        build_params_str << "max_degree:" << max_degree
                         << ", ef_construction:" << ef_construction
                         << ", alpha:" << alpha;

        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (const auto& group : k_spec) {
            total_searches += query_num * group.second.size() * thread_list.size();
            if (group.first > max_K) max_K = group.first;
        }
        size_t search_count = 0;

        std::vector<int64_t> all_ids(query_num * static_cast<size_t>(max_K), 0);
        std::vector<int64_t> all_nres(query_num, 0);
        std::vector<uint64_t> all_hops(query_num, 0), all_cmps(query_num, 0);

        std::cout << "Searching " << query_num << " queries across "
                  << k_spec.size() << " K groups and "
                  << thread_list.size() << " thread counts ("
                  << total_searches << " total searches)...\n";

        for (const auto& group : k_spec) {
            uint32_t K = group.first;
            const std::vector<uint32_t>& ef_values = group.second;
            for (uint32_t ef_search : ef_values) {
                std::ostringstream search_params_json;
                search_params_json << R"({"hgraph":{"ef_search":)" << ef_search << R"(}})";
                std::string search_params = search_params_json.str();

                std::ostringstream search_params_str;
                search_params_str << "ef_search:" << ef_search;

                for (int nthreads : thread_list) {
                    std::cout << "\nTesting K=" << K << ", ef_search=" << ef_search
                              << ", num_threads=" << nthreads << "...\n";

                    std::string search_error;

                    auto group_start = std::chrono::high_resolution_clock::now();
                    #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1)
                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        float* query_vec = queries + q_id * query_dim;

                        auto query = vsag::Dataset::Make();
                        query->NumElements(1)
                            ->Dim(static_cast<int64_t>(query_dim))
                            ->Float32Vectors(query_vec)
                            ->Owner(false);

                        auto knn_result = index->KnnSearch(query, static_cast<int64_t>(K), search_params);

                        if (!knn_result.has_value()) {
                            #pragma omp critical
                            if (search_error.empty()) {
                                search_error = "Error on KnnSearch (q_id=" + std::to_string(q_id) + "): "
                                               + knn_result.error().message;
                            }
                            continue;
                        }
                        auto result = knn_result.value();

                        std::string stats_json = result->GetStatistics();
                        all_hops[q_id] = extract_json_uint(stats_json, "hops");
                        all_cmps[q_id] = extract_json_uint(stats_json, "dist_cmp");

                        int64_t result_dim = result->GetDim();
                        std::memcpy(&all_ids[q_id * K], result->GetIds(), result_dim * sizeof(int64_t));
                        all_nres[q_id] = result_dim;
                    }
                    auto group_end = std::chrono::high_resolution_clock::now();

                    if (!search_error.empty()) {
                        std::cerr << "\n" << search_error << "\n";
                        out_file.close();
                        delete[] data;
                        delete[] queries;
                        return 1;
                    }

                    double group_time_sec = std::chrono::duration<double>(group_end - group_start).count();

                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        const int64_t* result_ids = &all_ids[q_id * K];

                        out_file << build_params_str.str() << "\t"
                                 << search_params_str.str() << "\t"
                                 << K << "\t"
                                 << q_id << "\t"
                                 << "vsag_hgraph" << "\t"
                                 << std::fixed << std::setprecision(9) << group_time_sec << "\t"
                                 << all_hops[q_id] << "\t"
                                 << all_cmps[q_id] << "\t";

                        for (int64_t i = 0; i < all_nres[q_id]; i++) {
                            if (i > 0) out_file << ",";
                            out_file << result_ids[i];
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
        delete[] data;
        delete[] queries;

        engine.Shutdown();
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
