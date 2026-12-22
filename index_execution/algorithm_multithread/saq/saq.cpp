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

#include "defines.hpp"
#include "index/ivf.hpp"
#include "quantization/config.h"
#include "utils/pool.hpp"

using saqlib::DistType;
using saqlib::FloatRowMat;
using saqlib::IVF;
using saqlib::PID;
using saqlib::QuantizeConfig;
using saqlib::QueryRuntimeMetrics;
using saqlib::SearcherConfig;

void print_usage(const char *program_name) {
    std::cerr << "Usage: " << program_name
              << " --data <data.fbin> --query <query.fbin>"
              << " --tsv_out_template <out_template>"
              << " --K <n_clusters>"
              << " --avg_bits <b1> [<b2> ...]"
              << " --nprobe_spec \"K1:n1,n2,...;K2:n1,n2,...;...\""
              << " --num_threads \"t1,t2,...\"\n";
    std::cerr << "\nNote: <out_template> must contain '{bits}' if multiple --avg_bits"
              << " values are given; it's substituted per IVF build.\n";
    std::cerr << "Note: distance is L2 only (upstream SAQ IP path is broken; for"
              << " unit-norm vectors L2 ranks identically to IP).\n";
    std::cerr << "\nExample:\n";
    std::cerr << "  " << program_name
              << " --data data.fbin --query query.fbin"
              << " --tsv_out_template '4096_b{bits}_results.tsv'"
              << " --K 4096 --avg_bits 2 4 8"
              << " --nprobe_spec \"10:8,16,32;100:32,64,128\"\n";
}

static bool load_fbin(const std::string &path, FloatRowMat &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Error: cannot open " << path << "\n";
        return false;
    }
    uint32_t npts, dim;
    f.read(reinterpret_cast<char *>(&npts), sizeof(uint32_t));
    f.read(reinterpret_cast<char *>(&dim), sizeof(uint32_t));
    if (!f) {
        std::cerr << "Error: cannot read header from " << path << "\n";
        return false;
    }
    out.resize(npts, dim);
    f.read(reinterpret_cast<char *>(out.data()),
           static_cast<std::streamsize>(npts) * dim * sizeof(float));
    if (!f) {
        std::cerr << "Error: cannot read body from " << path << "\n";
        return false;
    }
    return true;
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
    std::string spec_str;
    int n_clusters = 0;
    std::vector<float> avg_bits_values;
    std::string thread_spec = "1";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc)
            data_file = argv[++i];
        else if (arg == "--query" && i + 1 < argc)
            query_file = argv[++i];
        else if (arg == "--tsv_out_template" && i + 1 < argc)
            tsv_out_template = argv[++i];
        else if (arg == "--K" && i + 1 < argc)
            n_clusters = std::atoi(argv[++i]);
        else if (arg == "--nprobe_spec" && i + 1 < argc)
            spec_str = argv[++i];
        else if (arg == "--num_threads" && i + 1 < argc)
            thread_spec = argv[++i];
        else if (arg == "--avg_bits" && i + 1 < argc) {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                float v = static_cast<float>(std::atof(argv[++i]));
                if (v <= 0 || v > 13) {
                    std::cerr << "Error: --avg_bits values must be in (0,13], got " << v << "\n";
                    return 1;
                }
                avg_bits_values.push_back(v);
            }
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_file.empty() || query_file.empty() || tsv_out_template.empty() ||
        n_clusters == 0 || spec_str.empty() || avg_bits_values.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        print_usage(argv[0]);
        return 1;
    }
    if (avg_bits_values.size() > 1 &&
        tsv_out_template.find("{bits}") == std::string::npos) {
        std::cerr << "Error: --tsv_out_template must contain '{bits}' when multiple"
                  << " --avg_bits values are given.\n";
        return 1;
    }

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
        FloatRowMat data;
        if (!load_fbin(data_file, data)) return 1;
        size_t N = data.rows();
        size_t dim = data.cols();

        std::cout << "Loading queries...\n";
        FloatRowMat query;
        if (!load_fbin(query_file, query)) return 1;
        size_t NQ = query.rows();
        if (static_cast<size_t>(query.cols()) != dim) {
            std::cerr << "Error: query dim (" << query.cols() << ") != data dim (" << dim
                      << ")\n";
            return 1;
        }
        std::cout << "Data: " << N << " x " << dim << ", Queries: " << NQ << "\n";
        std::cout << "Thread list: ";
        for (size_t i = 0; i < thread_list.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << thread_list[i];
        }
        std::cout << "\n";

        std::cout << "Running k-means (faiss, K=" << n_clusters << ", dist=l2)...\n";
        auto km_start = std::chrono::high_resolution_clock::now();

        std::unique_ptr<faiss::IndexFlat> quantizer(new faiss::IndexFlatL2(dim));
        faiss::IndexIVFFlat ivf_train(quantizer.get(), dim, static_cast<size_t>(n_clusters),
                                      faiss::METRIC_L2);
        ivf_train.verbose = true;
        ivf_train.train(static_cast<faiss::idx_t>(N), data.data());

        FloatRowMat centroids(n_clusters, dim);
        quantizer->reconstruct_n(0, static_cast<faiss::idx_t>(n_clusters), centroids.data());

        std::vector<float> assign_dists(N);
        std::vector<faiss::idx_t> assign_labels(N);
        quantizer->search(static_cast<faiss::idx_t>(N), data.data(), 1,
                          assign_dists.data(), assign_labels.data());

        std::vector<PID> cluster_ids(N);
        for (size_t i = 0; i < N; i++) {
            cluster_ids[i] = static_cast<PID>(assign_labels[i]);
        }
        auto km_end = std::chrono::high_resolution_clock::now();
        std::cout << "K-means done in "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(km_end - km_start)
                         .count()
                  << " ms\n";

        std::vector<int64_t> cluster_sizes(n_clusters, 0);
        for (size_t i = 0; i < N; i++) {
            PID cid = cluster_ids[i];
            if (cid >= static_cast<PID>(n_clusters)) {
                std::cerr << "Error: bad cluster id " << cid << " at row " << i << "\n";
                return 1;
            }
            cluster_sizes[cid] += 1;
        }
        std::cout << "Cluster sizes: min="
                  << *std::min_element(cluster_sizes.begin(), cluster_sizes.end())
                  << " max="
                  << *std::max_element(cluster_sizes.begin(), cluster_sizes.end())
                  << " mean=" << (static_cast<double>(N) / n_clusters) << "\n";

        size_t total_searches = 0;
        uint32_t max_K = 0;
        for (size_t b = 0; b < avg_bits_values.size(); b++) {
            for (const auto &kv : k_spec)
                total_searches += NQ * kv.second.size() * thread_list.size();
        }
        for (const auto &kv : k_spec) {
            if (kv.first > max_K) max_K = kv.first;
        }
        size_t search_count = 0;

        std::vector<PID> all_ids(NQ * static_cast<size_t>(max_K), 0);
        std::vector<size_t> all_cmps(NQ, 0);

        for (float bits : avg_bits_values) {
            std::string tsv_path = tsv_out_template;
            const std::string ph = "{bits}";
            std::ostringstream bits_str;
            bits_str << bits;
            size_t pos = tsv_path.find(ph);
            while (pos != std::string::npos) {
                tsv_path.replace(pos, ph.size(), bits_str.str());
                pos = tsv_path.find(ph, pos);
            }

            std::ofstream out_file(tsv_path);
            if (!out_file) {
                std::cerr << "Error: cannot open output " << tsv_path << "\n";
                return 1;
            }
            out_file
                << "build_params\tsearch_params\tK\tq_id\talgorithm\tgroup_time\thops\tcmps\tneighbors\tnum_threads\n";

            std::cout << "\n=== Building SAQ IVF (K=" << n_clusters << ", avg_bits=" << bits
                      << ", dist=l2) -> " << tsv_path << " ===\n";

            QuantizeConfig cfg;
            cfg.avg_bits = bits;
            cfg.enable_segmentation = true;
            cfg.single.quant_type = saqlib::BaseQuantType::CAQ;
            cfg.single.random_rotation = true;
            cfg.single.use_fastscan = true;
            cfg.single.caq_adj_rd_lmt = 6;
            cfg.single.caq_adj_eps = 1e-8f;

            auto build_start = std::chrono::high_resolution_clock::now();
            IVF ivf(N, dim, static_cast<size_t>(n_clusters), cfg);
            ivf.construct(data, centroids, cluster_ids.data(),
                          /*num_threads=*/64, /*use_1_centroid=*/false);
            auto build_end = std::chrono::high_resolution_clock::now();
            std::cout
                << "Index built in "
                << std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start)
                       .count()
                << " ms\n";

            SearcherConfig scfg;
            scfg.dist_type = DistType::L2Sqr;
            scfg.searcher_vars_bound_m = 4.0f;

            std::ostringstream build_params_str;
            build_params_str << "K:" << n_clusters << ",avg_bits:" << bits;

            for (const auto &[topK, nprobes] : k_spec) {
                std::vector<PID> results(topK);
                for (size_t nprobe : nprobes) {
                    std::ostringstream search_params_str;
                    search_params_str << "nprobe:" << nprobe;

                    for (int nthreads : thread_list) {
                        std::cout << "\nTesting avg_bits=" << bits << ", K=" << topK
                                  << ", nprobe=" << nprobe << ", num_threads=" << nthreads
                                  << "...\n";

                        auto group_start = std::chrono::high_resolution_clock::now();
                        #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if (nthreads > 1) firstprivate(results)
                        for (size_t qi = 0; qi < NQ; qi++) {
                            QueryRuntimeMetrics metrics;
                            ivf.search(query.row(qi), static_cast<size_t>(topK), nprobe, scfg,
                                       results.data(), &metrics);

                            std::memcpy(&all_ids[qi * topK], results.data(), topK * sizeof(PID));
                            all_cmps[qi] = metrics.total_comp_cnt;
                        }
                        auto group_end = std::chrono::high_resolution_clock::now();

                        double group_time_sec = std::chrono::duration<double>(group_end - group_start).count();

                        for (size_t qi = 0; qi < NQ; qi++) {
                            const PID *results = &all_ids[qi * topK];

                            out_file << build_params_str.str() << "\t" << search_params_str.str()
                                     << "\t" << topK << "\t" << qi << "\t"
                                     << "saq"
                                     << "\t" << std::fixed << std::setprecision(9) << group_time_sec
                                     << "\t" << nprobe << "\t" << all_cmps[qi] << "\t";
                            for (uint32_t i = 0; i < topK; i++) {
                                if (i > 0) out_file << ",";
                                out_file << results[i];
                            }
                            out_file << "\t" << nthreads << "\n";

                            search_count++;
                            if ((qi + 1) % 100 == 0 || qi == NQ - 1) {
                                std::cout << "  Processed " << (qi + 1) << "/" << NQ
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
