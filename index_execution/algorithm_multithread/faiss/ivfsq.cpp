#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <iomanip>
#include <cstring>
#include <algorithm>
#include <map>
#include <faiss/IndexFlat.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/IndexIVF.h>

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data_file> --query <query_file> --tsv_out <output_file>"
              << " --nlist <nlist> --qtype <qtype> --nprobe_spec \"K1:n1,n2,...;K2:n1,n2,...;...\""
              << " --dist <l2|ip> --num_threads \"t1,t2,...\"\n";
    std::cerr << "  qtype: 8bit | 4bit | 6bit | 8bit_uniform | 4bit_uniform | fp16 | bf16\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.bin --query query.bin --tsv_out results.tsv"
              << " --nlist 100 --qtype 8bit --nprobe_spec \"10:10,20,40;100:40,80,160\" --dist ip --num_threads \"1,4,8\"\n";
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
    if (result.empty()) throw std::runtime_error("empty --nprobe_spec");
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

int main(int argc, char** argv) {
    std::string data_file, query_file, tsv_out, spec_str;
    std::string dist = "ip";
    std::string thread_spec = "1";
    std::string qtype_str = "8bit";
    uint32_t nlist = 0;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_file = argv[++i];
        else if (arg == "--tsv_out" && i + 1 < argc) tsv_out = argv[++i];
        else if (arg == "--nlist" && i + 1 < argc) nlist = std::atoi(argv[++i]);
        else if (arg == "--qtype" && i + 1 < argc) qtype_str = argv[++i];
        else if (arg == "--dist" && i + 1 < argc) dist = argv[++i];
        else if (arg == "--nprobe_spec" && i + 1 < argc) spec_str = argv[++i];
        else if (arg == "--num_threads" && i + 1 < argc) thread_spec = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out.empty() ||
        nlist == 0 || spec_str.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }

    if (dist != "l2" && dist != "ip") {
        std::cerr << "Error: Invalid distance metric '" << dist << "'. Must be 'l2' or 'ip'\n";
        print_usage(argv[0]);
        return 1;
    }

    faiss::ScalarQuantizer::QuantizerType qtype;
    if      (qtype_str == "8bit")         qtype = faiss::ScalarQuantizer::QT_8bit;
    else if (qtype_str == "4bit")         qtype = faiss::ScalarQuantizer::QT_4bit;
    else if (qtype_str == "6bit")         qtype = faiss::ScalarQuantizer::QT_6bit;
    else if (qtype_str == "8bit_uniform") qtype = faiss::ScalarQuantizer::QT_8bit_uniform;
    else if (qtype_str == "4bit_uniform") qtype = faiss::ScalarQuantizer::QT_4bit_uniform;
    else if (qtype_str == "fp16")         qtype = faiss::ScalarQuantizer::QT_fp16;
    else if (qtype_str == "bf16")         qtype = faiss::ScalarQuantizer::QT_bf16;
    else {
        std::cerr << "Error: Invalid qtype '" << qtype_str << "'\n";
        print_usage(argv[0]);
        return 1;
    }

    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> k_spec;
    try {
        k_spec = parse_k_spec(spec_str);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing --nprobe_spec: " << e.what() << "\n";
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
        if (!read_bin_metadata(data_file, data_num, data_dim)) return 1;

        size_t query_num, query_dim;
        if (!read_bin_metadata(query_file, query_num, query_dim)) return 1;

        if (data_dim != query_dim) {
            std::cerr << "Error: Data dimension (" << data_dim
                      << ") != Query dimension (" << query_dim << ")\n";
            return 1;
        }

        std::cout << "Data: " << data_num << " points, " << data_dim << " dims\n";
        std::cout << "Query: " << query_num << " points, " << query_dim << " dims\n";
        std::cout << "Parameters: nlist=" << nlist << ", qtype=" << qtype_str << ", dist=" << dist << "\n";
        std::cout << "K spec:\n";
        for (const auto& [k, values] : k_spec) {
            std::cout << "  K=" << k << " -> nprobe: ";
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

        std::cout << "Loading data...\n";
        std::vector<float> data(data_num * data_dim);
        if (!load_bin_data(data_file, data.data(), data_num, data_dim)) return 1;

        std::cout << "Building index...\n";
        auto build_start = std::chrono::high_resolution_clock::now();

        faiss::MetricType metric = (dist == "l2") ? faiss::METRIC_L2 : faiss::METRIC_INNER_PRODUCT;
        faiss::IndexFlat* quantizer = (dist == "l2")
            ? static_cast<faiss::IndexFlat*>(new faiss::IndexFlatL2(data_dim))
            : static_cast<faiss::IndexFlat*>(new faiss::IndexFlatIP(data_dim));

        faiss::IndexIVFScalarQuantizer index(quantizer, data_dim, nlist, qtype, metric);
        index.own_fields = true;

        index.train(data_num, data.data());
        index.add(data_num, data.data());

        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        std::cout << "Index built in " << build_time.count() << " ms\n";

        std::cout << "Loading queries...\n";
        std::vector<float> queries(query_num * query_dim);
        if (!load_bin_data(query_file, queries.data(), query_num, query_dim)) return 1;

        std::ofstream out_file(tsv_out);
        if (!out_file.is_open()) {
            std::cerr << "Error: Cannot open output file: " << tsv_out << "\n";
            return 1;
        }
        out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops\tcmps\tneighbors\tnum_threads\n";

        std::ostringstream build_params_str;
        build_params_str << "nlist:" << nlist << ", qtype:" << qtype_str;

        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (const auto& [k, values] : k_spec) {
            total_searches += query_num * values.size() * thread_list.size();
            if (k > max_K) max_K = k;
        }
        size_t search_count = 0;

        std::vector<faiss::idx_t> all_ids(query_num * static_cast<size_t>(max_K), 0);

        // hops/cmps computed outside the timed search: faiss::indexIVF_stats is process-wide.
        std::map<uint32_t, std::pair<std::vector<size_t>, std::vector<size_t>>> probe_stats_cache;
        auto get_probe_stats = [&](uint32_t nprobe) -> const std::pair<std::vector<size_t>, std::vector<size_t>>& {
            auto it = probe_stats_cache.find(nprobe);
            if (it != probe_stats_cache.end()) return it->second;
            size_t np = std::min<size_t>(nprobe, index.nlist);
            std::vector<faiss::idx_t> keys(np);
            std::vector<float> coarse_dis(np);
            std::vector<size_t> q_hops(query_num, 0), q_cmps(query_num, 0);
            for (size_t q_id = 0; q_id < query_num; q_id++) {
                index.quantizer->search(1, queries.data() + q_id * query_dim, np,
                                        coarse_dis.data(), keys.data());
                for (size_t j = 0; j < np; j++) {
                    if (keys[j] < 0) continue;
                    size_t list_size = index.invlists->list_size(keys[j]);
                    if (list_size == 0) continue;
                    q_hops[q_id]++;
                    q_cmps[q_id] += list_size;
                }
            }
            return probe_stats_cache.emplace(nprobe, std::make_pair(std::move(q_hops), std::move(q_cmps)))
                .first->second;
        };

        std::cout << "Searching " << query_num << " queries across "
                  << k_spec.size() << " K groups and "
                  << thread_list.size() << " thread counts ("
                  << total_searches << " total searches)...\n";

        for (const auto& [K, nprobe_values] : k_spec) {
            std::vector<faiss::idx_t> indices(K);
            std::vector<float>        distances(K);

            for (uint32_t nprobe : nprobe_values) {
                index.nprobe = nprobe;

                std::ostringstream search_params_str;
                search_params_str << "nprobe:" << nprobe;

                const auto& [query_hops, query_cmps] = get_probe_stats(nprobe);

                for (int nthreads : thread_list) {
                    std::cout << "\nTesting K=" << K << ", nprobe=" << nprobe
                              << ", num_threads=" << nthreads << "...\n";

                    auto group_start = std::chrono::high_resolution_clock::now();
                    #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1) firstprivate(indices, distances)
                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        float* query = queries.data() + q_id * query_dim;

                        index.search(1, query, K, distances.data(), indices.data());

                        std::memcpy(&all_ids[q_id * K], indices.data(), K * sizeof(faiss::idx_t));
                    }
                    auto group_end = std::chrono::high_resolution_clock::now();

                    double group_time_sec = std::chrono::duration<double>(group_end - group_start).count();

                    for (size_t q_id = 0; q_id < query_num; q_id++) {
                        const faiss::idx_t* indices = &all_ids[q_id * K];

                        out_file << build_params_str.str() << "\t"
                                 << search_params_str.str() << "\t"
                                 << K << "\t"
                                 << q_id << "\t"
                                 << "faiss_ivfsq" << "\t"
                                 << std::fixed << std::setprecision(9) << group_time_sec << "\t"
                                 << query_hops[q_id] << "\t"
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
