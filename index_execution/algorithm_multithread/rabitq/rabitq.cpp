#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/index/ivf/ivf.hpp"
#include "rabitqlib/utils/io.hpp"

using PID = rabitqlib::PID;
using data_type = rabitqlib::RowMajorArray<float>;
using id_type = rabitqlib::RowMajorArray<PID>;

void print_usage(const char *program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data.fbin> --query <query.fbin>"
              << " --tsv_out_template <out_template>"
              << " --nlist <n_clusters>"
              << " --total_bits <b1> [<b2> ...]"
              << " --nprobe_spec \"K1:n1,n2,...;K2:n1,n2,...;...\""
              << " --dist <l2|ip>"
              << " --num_threads \"t1,t2,...\"\n";
    std::cerr << "\nNote: <out_template> must contain '{bits}' if multiple --total_bits"
              << " values are given; it's substituted per IVF build.\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.fbin --query query.fbin"
              << " --tsv_out_template '4096_b{bits}_results.tsv'"
              << " --nlist 4096 --total_bits 3 5 7"
              << " --nprobe_spec \"10:8,16,32;100:32,64,128\" --dist ip\n";
}

static std::vector<std::pair<uint32_t, std::vector<size_t>>>
parse_nprobe_spec(const std::string &spec) {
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
    if (result.empty()) throw std::runtime_error("empty --nprobe_spec");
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

int main(int argc, char **argv) {
    std::string data_file, query_file, tsv_out_template;
    std::string dist = "ip";
    std::string spec_str;
    int nlist = 0;
    std::vector<size_t> total_bits_values;
    std::string thread_spec = "1";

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
        else if (arg == "--nprobe_spec" && i + 1 < argc)
            spec_str = argv[++i];
        else if (arg == "--num_threads" && i + 1 < argc)
            thread_spec = argv[++i];
        else if (arg == "--total_bits" && i + 1 < argc) {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                int v = std::atoi(argv[++i]);
                if (v < 1 || v > 9) {
                    std::cerr << "Error: --total_bits values must be in [1,9], got " << v
                              << "\n";
                    return 1;
                }
                total_bits_values.push_back(static_cast<size_t>(v));
            }
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out_template.empty() || nlist == 0 ||
        spec_str.empty() || total_bits_values.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }

    if (total_bits_values.size() > 1 &&
        tsv_out_template.find("{bits}") == std::string::npos) {
        std::cerr << "Error: --tsv_out_template must contain '{bits}' when multiple"
                  << " --total_bits values are given (would otherwise overwrite).\n";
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
        k_spec = parse_nprobe_spec(spec_str);
    } catch (const std::exception &e) {
        std::cerr << "Error parsing --nprobe_spec: " << e.what() << "\n";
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

        std::vector<int64_t> cluster_sizes(nlist, 0);
        for (size_t i = 0; i < data_num; i++) {
            PID cid = cluster_ids(i, 0);
            if (cid >= static_cast<PID>(nlist)) {
                std::cerr << "Error: bad cluster id " << cid << " at row " << i << "\n";
                return 1;
            }
            cluster_sizes[cid] += 1;
        }
        int64_t min_cs = *std::min_element(cluster_sizes.begin(), cluster_sizes.end());
        int64_t max_cs = *std::max_element(cluster_sizes.begin(), cluster_sizes.end());
        std::cout << "Cluster sizes: min=" << min_cs << " max=" << max_cs
                  << " mean=" << (static_cast<double>(data_num) / nlist) << "\n";

        std::vector<float> centroid_norms;
        if (dist == "l2") {
            centroid_norms.assign(nlist, 0.0f);
            for (int j = 0; j < nlist; j++) {
                const float *c = &centroids(j, 0);
                float s = 0.0f;
                for (size_t d = 0; d < dim; d++) s += c[d] * c[d];
                centroid_norms[j] = s;
            }
        }
        std::vector<std::vector<float>> query_centroid_scores(
            query_num, std::vector<float>(nlist));
        for (size_t qi = 0; qi < query_num; qi++) {
            const float *q = &query(qi, 0);
            for (int j = 0; j < nlist; j++) {
                const float *c = &centroids(j, 0);
                float ip = 0.0f;
                for (size_t d = 0; d < dim; d++) ip += q[d] * c[d];
                query_centroid_scores[qi][j] =
                    (dist == "l2") ? (-2.0f * ip + centroid_norms[j]) : -ip;
            }
        }
        std::cout << "Pre-computed query-centroid scores.\n";

        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (size_t b = 0; b < total_bits_values.size(); b++) {
            for (const auto &kv : k_spec)
                total_searches += query_num * kv.second.size() * thread_list.size();
        }
        for (const auto &kv : k_spec) {
            if (kv.first > max_K) max_K = kv.first;
        }
        size_t search_count = 0;

        std::vector<PID> all_ids(query_num * static_cast<size_t>(max_K), 0);

        auto compute_query_cmps = [&](size_t nprobe) -> std::vector<int64_t> {
            std::vector<int64_t> q_cmps(query_num);
            size_t cap = std::min(nprobe, static_cast<size_t>(nlist));
            if (cap >= static_cast<size_t>(nlist)) {
                int64_t total = std::accumulate(cluster_sizes.begin(), cluster_sizes.end(),
                                                static_cast<int64_t>(0));
                std::fill(q_cmps.begin(), q_cmps.end(), total);
            } else {
                std::vector<int> idx_buf(nlist);
                for (size_t qi = 0; qi < query_num; qi++) {
                    std::iota(idx_buf.begin(), idx_buf.end(), 0);
                    std::nth_element(idx_buf.begin(), idx_buf.begin() + cap, idx_buf.end(),
                                     [&](int a, int b) {
                                         return query_centroid_scores[qi][a] <
                                                query_centroid_scores[qi][b];
                                     });
                    int64_t cmps = 0;
                    for (size_t j = 0; j < cap; j++) cmps += cluster_sizes[idx_buf[j]];
                    q_cmps[qi] = cmps;
                }
            }
            return q_cmps;
        };

        for (size_t bits : total_bits_values) {
            std::string tsv_path = tsv_out_template;
            {
                const std::string ph = "{bits}";
                size_t pos = tsv_path.find(ph);
                while (pos != std::string::npos) {
                    tsv_path.replace(pos, ph.size(), std::to_string(bits));
                    pos = tsv_path.find(ph, pos);
                }
            }

            std::ofstream out_file(tsv_path);
            if (!out_file.is_open()) {
                std::cerr << "Error: Cannot open output file: " << tsv_path << "\n";
                return 1;
            }
            out_file << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops\tcmps"
                        "\tneighbors\tnum_threads\n";

            std::cout << "\n=== Building IVF (nlist=" << nlist << ", total_bits=" << bits
                      << ", dist=" << dist << ") -> " << tsv_path << " ===\n";
            auto build_start = std::chrono::high_resolution_clock::now();

            rabitqlib::ivf::IVF ivf(data_num, dim, static_cast<size_t>(nlist), bits,
                                    metric_type);
            ivf.construct(data.data(), centroids.data(), cluster_ids.data(),
                          false /* faster_quant */);

            auto build_end = std::chrono::high_resolution_clock::now();
            auto build_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
            std::cout << "Index built in " << build_ms.count() << " ms\n";

            std::ostringstream build_params_str;
            build_params_str << "nlist:" << nlist << ",total_bits:" << bits;

            for (const auto &[K, nprobes] : k_spec) {
                std::vector<PID> results(K);

                for (size_t nprobe : nprobes) {
                    std::ostringstream search_params_str;
                    search_params_str << "nprobe:" << nprobe;

                    std::vector<int64_t> query_cmps = compute_query_cmps(nprobe);

                    for (int nthreads : thread_list) {
                        std::cout << "\nTesting total_bits=" << bits << ", K=" << K
                                  << ", nprobe=" << nprobe << ", num_threads=" << nthreads
                                  << "...\n";

                        auto group_start = std::chrono::high_resolution_clock::now();
                        #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1) firstprivate(results)
                        for (size_t qi = 0; qi < query_num; qi++) {
                            ivf.search(&query(qi, 0), static_cast<size_t>(K), nprobe,
                                       results.data(), true /* use_hacc */);

                            std::memcpy(&all_ids[qi * K], results.data(), K * sizeof(PID));
                        }
                        auto group_end = std::chrono::high_resolution_clock::now();

                        double group_time_sec = std::chrono::duration<double>(group_end - group_start).count();

                        for (size_t qi = 0; qi < query_num; qi++) {
                            const PID *results = &all_ids[qi * K];

                            out_file << build_params_str.str() << "\t" << search_params_str.str()
                                     << "\t" << K << "\t" << qi << "\t"
                                     << "rabitq"
                                     << "\t" << std::fixed << std::setprecision(9) << group_time_sec
                                     << "\t" << nprobe << "\t" << query_cmps[qi] << "\t";
                            for (uint32_t i = 0; i < K; i++) {
                                if (i > 0) out_file << ",";
                                out_file << results[i];
                            }
                            out_file << "\t" << nthreads << "\n";

                            search_count++;
                            if ((qi + 1) % 100 == 0 || qi == query_num - 1) {
                                std::cout << "  Processed " << (qi + 1) << "/" << query_num
                                          << " queries (" << search_count << "/" << total_searches
                                          << " total)\r" << std::flush;
                            }
                        }
                        std::cout << std::endl;
                    }
                }
            }
            out_file.close();
        }

        std::cout << "\nDone! Results written using template: " << tsv_out_template << "\n";
        return 0;

    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
