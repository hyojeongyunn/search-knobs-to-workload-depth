#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/index/hnsw/hnsw.hpp"
#include "rabitqlib/utils/io.hpp"

using PID = rabitqlib::PID;
using data_type = rabitqlib::RowMajorArray<float>;
using id_type = rabitqlib::RowMajorArray<PID>;

void print_usage(const char *program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data.fbin> --query <query.fbin>"
              << " --tsv_out_template <out_template>"
              << " --nlist <n_clusters>"
              << " --m <m1> [m2 ...]"
              << " --ef_construction <e1> [e2 ...]"
              << " --total_bits <b1> [b2 ...]"
              << " --ef_search_spec \"K1:ef1,ef2,...;K2:ef1,ef2,...;...\""
              << " --dist <l2|ip>"
              << " [--build_threads <n>]"
              << " [--num_threads \"t1,t2,...\"]\n";
    std::cerr << "\nNote: <out_template> may contain '{m}', '{ef_construction}' and"
              << " '{bits}'; each is substituted per HNSW build. A placeholder is"
              << " REQUIRED for any of --m / --ef_construction / --total_bits that"
              << " is given more than one value (otherwise builds would overwrite"
              << " the same file).\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.fbin --query query.fbin"
              << " --tsv_out_template 'M{m}_efc{ef_construction}_b{bits}_results.tsv'"
              << " --nlist 4096 --m 16 32 --ef_construction 200 --total_bits 5 7"
              << " --ef_search_spec \"10:100,200;100:500,1000\" --dist ip\n";
}

static std::vector<std::pair<uint32_t, std::vector<size_t>>>
parse_ef_search_spec(const std::string &spec) {
    std::vector<std::pair<uint32_t, std::vector<size_t>>> result;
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
        std::vector<size_t> values;
        std::stringstream vs(group.substr(colon + 1));
        std::string v;
        while (std::getline(vs, v, ',')) {
            if (v.empty()) continue;
            int val = std::atoi(v.c_str());
            if (val <= 0) throw std::runtime_error("value must be > 0 in spec group: " + group);
            values.push_back(static_cast<size_t>(val));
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
parse_thread_list(const std::string &spec) {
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

static std::vector<size_t> parse_int_list(int argc, char **argv, int &i) {
    std::vector<size_t> values;
    while (i + 1 < argc && argv[i + 1][0] != '-') {
        int v = std::atoi(argv[++i]);
        if (v <= 0) {
            throw std::runtime_error("values must be > 0");
        }
        values.push_back(static_cast<size_t>(v));
    }
    return values;
}

static void substitute(std::string &s, const std::string &placeholder,
                       const std::string &value) {
    size_t pos = s.find(placeholder);
    while (pos != std::string::npos) {
        s.replace(pos, placeholder.size(), value);
        pos = s.find(placeholder, pos + value.size());
    }
}

int main(int argc, char **argv) {
    std::string data_file, query_file, tsv_out_template;
    std::string dist = "ip";
    std::string spec_str;
    int nlist = 0;
    int build_threads = 0;
    std::vector<size_t> m_values, ef_construction_values, total_bits_values;
    std::string thread_spec = "1";

    try {
        for (int i = 1; i < argc; i++) {
            std::string arg = argv[i];
            if (arg == "--data" && i + 1 < argc)
                data_file = argv[++i];
            else if (arg == "--query" && i + 1 < argc)
                query_file = argv[++i];
            else if (arg == "--tsv_out_template" && i + 1 < argc)
                tsv_out_template = argv[++i];
            else if (arg == "--nlist" && i + 1 < argc)
                nlist = std::atoi(argv[++i]);
            else if (arg == "--dist" && i + 1 < argc)
                dist = argv[++i];
            else if (arg == "--build_threads" && i + 1 < argc)
                build_threads = std::atoi(argv[++i]);
            else if (arg == "--ef_search_spec" && i + 1 < argc)
                spec_str = argv[++i];
            else if (arg == "--num_threads" && i + 1 < argc)
                thread_spec = argv[++i];
            else if (arg == "--m")
                m_values = parse_int_list(argc, argv, i);
            else if (arg == "--ef_construction")
                ef_construction_values = parse_int_list(argc, argv, i);
            else if (arg == "--total_bits") {
                total_bits_values = parse_int_list(argc, argv, i);
                for (size_t b : total_bits_values) {
                    if (b < 1 || b > 9) {
                        std::cerr << "Error: --total_bits values must be in [1,9], got "
                                  << b << "\n";
                        return 1;
                    }
                }
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }
    } catch (const std::exception &e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n";
        print_usage(argv[0]);
        return 1;
    }

    if (data_file.empty() || query_file.empty() || tsv_out_template.empty() || nlist == 0 ||
        spec_str.empty() || m_values.empty() || ef_construction_values.empty() ||
        total_bits_values.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }

    auto require_placeholder = [&](const std::vector<size_t> &vals,
                                   const std::string &ph, const std::string &flag) -> bool {
        if (vals.size() > 1 && tsv_out_template.find(ph) == std::string::npos) {
            std::cerr << "Error: --tsv_out_template must contain '" << ph
                      << "' when multiple " << flag << " values are given.\n";
            return false;
        }
        return true;
    };
    if (!require_placeholder(m_values, "{m}", "--m") ||
        !require_placeholder(ef_construction_values, "{ef_construction}",
                             "--ef_construction") ||
        !require_placeholder(total_bits_values, "{bits}", "--total_bits")) {
        return 1;
    }

    if (dist != "l2" && dist != "ip") {
        std::cerr << "Error: Invalid distance metric '" << dist << "'. Must be 'l2' or 'ip'\n";
        print_usage(argv[0]);
        return 1;
    }
    rabitqlib::MetricType metric_type =
        (dist == "ip") ? rabitqlib::METRIC_IP : rabitqlib::METRIC_L2;

    std::vector<std::pair<uint32_t, std::vector<size_t>>> k_spec;
    try {
        k_spec = parse_ef_search_spec(spec_str);
    } catch (const std::exception &e) {
        std::cerr << "Error parsing --ef_search_spec: " << e.what() << "\n";
        return 1;
    }

    std::vector<int> thread_list;
    try {
        thread_list = parse_thread_list(thread_spec);
    } catch (const std::exception &e) {
        std::cerr << "Error parsing --num_threads: " << e.what() << "\n";
        return 1;
    }

    try {
        std::cout << "Loading data...\n";
        data_type data;
        rabitqlib::load_bin<float, data_type>(data_file.c_str(), data);
        size_t data_num = data.rows();
        size_t dim = data.cols();

        std::cout << "Loading queries...\n";
        data_type query;
        rabitqlib::load_bin<float, data_type>(query_file.c_str(), query);
        size_t query_num = query.rows();
        if (static_cast<size_t>(query.cols()) != dim) {
            std::cerr << "Error: Query dim (" << query.cols() << ") != data dim (" << dim
                      << ")\n";
            return 1;
        }
        std::cout << "Thread list: ";
        for (size_t i = 0; i < thread_list.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << thread_list[i];
        }
        std::cout << "\n";

        std::cout << "Running k-means clustering (faiss, nlist=" << nlist
                  << ", dist=" << dist << ")...\n";
        auto km_start = std::chrono::high_resolution_clock::now();

        faiss::MetricType faiss_metric =
            (dist == "l2") ? faiss::METRIC_L2 : faiss::METRIC_INNER_PRODUCT;
        std::unique_ptr<faiss::IndexFlat> quantizer(
            (dist == "l2") ? static_cast<faiss::IndexFlat *>(new faiss::IndexFlatL2(dim))
                           : static_cast<faiss::IndexFlat *>(new faiss::IndexFlatIP(dim)));
        faiss::IndexIVFFlat ivf_train(quantizer.get(), dim, static_cast<size_t>(nlist),
                                      faiss_metric);
        ivf_train.verbose = true;
        ivf_train.train(static_cast<faiss::idx_t>(data_num), data.data());

        data_type centroids(nlist, dim);
        quantizer->reconstruct_n(0, static_cast<faiss::idx_t>(nlist), centroids.data());

        std::vector<float> assign_dists(data_num);
        std::vector<faiss::idx_t> assign_labels(data_num);
        quantizer->search(static_cast<faiss::idx_t>(data_num), data.data(), 1,
                          assign_dists.data(), assign_labels.data());

        id_type cluster_ids(data_num, 1);
        for (size_t i = 0; i < data_num; i++) {
            cluster_ids(i, 0) = static_cast<PID>(assign_labels[i]);
        }

        auto km_end = std::chrono::high_resolution_clock::now();
        auto km_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(km_end - km_start);
        std::cout << "K-means done in " << km_ms.count() << " ms\n";

        size_t total_builds =
            m_values.size() * ef_construction_values.size() * total_bits_values.size();
        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (const auto &kv : k_spec) {
            total_searches += query_num * kv.second.size() * thread_list.size();
            if (kv.first > max_K) max_K = kv.first;
        }
        total_searches *= total_builds;
        size_t search_count = 0;
        size_t build_idx = 0;

        std::vector<PID> all_ids(query_num * static_cast<size_t>(max_K), 0);
        std::vector<uint32_t> all_nres(query_num, 0);
        std::vector<long> all_hops(query_num, 0), all_cmps(query_num, 0);

        for (size_t m : m_values) {
            for (size_t ef_construction : ef_construction_values) {
                for (size_t bits : total_bits_values) {
                    build_idx++;

                    std::string tsv_path = tsv_out_template;
                    substitute(tsv_path, "{m}", std::to_string(m));
                    substitute(tsv_path, "{ef_construction}",
                               std::to_string(ef_construction));
                    substitute(tsv_path, "{bits}", std::to_string(bits));

                    std::ofstream out_file(tsv_path);
                    if (!out_file.is_open()) {
                        std::cerr << "Error: Cannot open output file: " << tsv_path << "\n";
                        return 1;
                    }
                    out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops"
                                "\tcmps\tneighbors\tnum_threads\n";

                    std::cout << "\n=== Building HNSW [" << build_idx << "/" << total_builds
                              << "] (m=" << m << ", ef_construction=" << ef_construction
                              << ", total_bits=" << bits << ", nlist=" << nlist
                              << ", dist=" << dist << ") -> " << tsv_path << " ===\n";
                    auto build_start = std::chrono::high_resolution_clock::now();

                    size_t random_seed = 100;
                    std::unique_ptr<rabitqlib::hnsw::HierarchicalNSW> hnsw(
                        new rabitqlib::hnsw::HierarchicalNSW(data_num, dim, bits, m,
                                                             ef_construction, random_seed,
                                                             metric_type));
                    hnsw->construct(static_cast<size_t>(nlist), centroids.data(), data_num,
                                    data.data(), cluster_ids.data(),
                                    static_cast<size_t>(build_threads),
                                    false /* faster_quant */);

                    auto build_end = std::chrono::high_resolution_clock::now();
                    auto build_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        build_end - build_start);
                    std::cout << "Index built in " << build_ms.count() << " ms\n";

                    std::ostringstream build_params_str;
                    build_params_str << "nlist:" << nlist << ",m:" << m
                                     << ",ef_construction:" << ef_construction
                                     << ",total_bits:" << bits;

                    for (const auto &[K, ef_values] : k_spec) {
                        for (size_t ef_search : ef_values) {
                            std::ostringstream search_params_str;
                            search_params_str << "ef_search:" << ef_search;

                            for (int nthreads : thread_list) {
                                std::cout << "\nTesting m=" << m << ", ef_construction="
                                          << ef_construction << ", total_bits=" << bits
                                          << ", K=" << K << ", ef_search=" << ef_search
                                          << ", num_threads=" << nthreads << "...\n";

                                auto group_start = std::chrono::high_resolution_clock::now();
                                #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1)
                                for (size_t qi = 0; qi < query_num; qi++) {
                                    std::vector<std::vector<std::pair<float, PID>>> res =
                                        hnsw->search(&query(qi, 0), 1, static_cast<size_t>(K),
                                                     ef_search, 1 /* thread_num */);

                                    const std::vector<std::pair<float, PID>> &neighbors =
                                        res[0];
                                    for (size_t i = 0; i < neighbors.size(); i++) {
                                        all_ids[qi * K + i] = neighbors[i].second;
                                    }
                                    all_nres[qi] = static_cast<uint32_t>(neighbors.size());
                                }
                                auto group_end = std::chrono::high_resolution_clock::now();

                                double group_time_sec =
                                    std::chrono::duration<double>(group_end - group_start).count();

                                for (size_t qi = 0; qi < query_num; qi++) {
                                    const PID *neighbors = &all_ids[qi * K];

                                    out_file << build_params_str.str() << "\t"
                                             << search_params_str.str() << "\t" << K << "\t" << qi
                                             << "\t"
                                             << "hnsw_rabitq"
                                             << "\t" << std::fixed << std::setprecision(9)
                                             << group_time_sec << "\t" << all_hops[qi] << "\t"
                                             << all_cmps[qi] << "\t";
                                    for (uint32_t i = 0; i < all_nres[qi]; i++) {
                                        if (i > 0) out_file << ",";
                                        out_file << neighbors[i];
                                    }
                                    out_file << "\t" << nthreads << "\n";

                                    search_count++;
                                    if ((qi + 1) % 100 == 0 || qi == query_num - 1) {
                                        std::cout << "  Processed " << (qi + 1) << "/" << query_num
                                                  << " queries (" << search_count << "/"
                                                  << total_searches << " total)\r" << std::flush;
                                    }
                                }
                                std::cout << std::endl;
                            }
                        }
                    }
                    out_file.close();
                }
            }
        }

        std::cout << "\nDone! Results written using template: " << tsv_out_template << "\n";
        return 0;

    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
