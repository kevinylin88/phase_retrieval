#include "phase_retrieval.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef PR_SOURCE_DIR
#define PR_SOURCE_DIR "."
#endif

namespace {

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n"
        << "  --n N              signal length, default 1024\n"
        << "  --full             use n=601*541=325141\n"
        << "  --L L              number of coded masks, default 20\n"
        << "  --ilm-iters K      ILM iterations, default 15\n"
        << "  --wf-iters K       WF iterations, default 200\n"
        << "  --cg-iters K       CG iterations per ILM step, default 50\n"
        << "  --wf-step MU       fixed initial WF step; default automatic\n"
        << "  --init-noise S     initial perturbation level, default 0.35\n"
        << "  --seed S           RNG seed, default 1234\n"
        << "  --output-dir DIR   output directory, default results\n"
        << "  --no-plot          only write convergence.csv\n";
}

int read_int_arg(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value after ") + argv[i]);
    }
    return std::stoi(argv[++i]);
}

double read_double_arg(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value after ") + argv[i]);
    }
    return std::stod(argv[++i]);
}

std::string read_string_arg(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value after ") + argv[i]);
    }
    return argv[++i];
}

pr::Options parse_args(int argc, char** argv) {
    pr::Options opt;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            std::exit(0);
        } else if (std::strcmp(argv[i], "--n") == 0) {
            opt.n = read_int_arg(i, argc, argv);
        } else if (std::strcmp(argv[i], "--full") == 0) {
            opt.n = 601 * 541;
        } else if (std::strcmp(argv[i], "--L") == 0) {
            opt.L = read_int_arg(i, argc, argv);
        } else if (std::strcmp(argv[i], "--ilm-iters") == 0) {
            opt.ilm_iters = read_int_arg(i, argc, argv);
        } else if (std::strcmp(argv[i], "--wf-iters") == 0) {
            opt.wf_iters = read_int_arg(i, argc, argv);
        } else if (std::strcmp(argv[i], "--cg-iters") == 0) {
            opt.cg_iters = read_int_arg(i, argc, argv);
        } else if (std::strcmp(argv[i], "--wf-step") == 0) {
            opt.wf_step = read_double_arg(i, argc, argv);
        } else if (std::strcmp(argv[i], "--init-noise") == 0) {
            opt.init_noise = read_double_arg(i, argc, argv);
        } else if (std::strcmp(argv[i], "--seed") == 0) {
            opt.seed = static_cast<unsigned>(read_int_arg(i, argc, argv));
        } else if (std::strcmp(argv[i], "--output-dir") == 0) {
            opt.output_dir = read_string_arg(i, argc, argv);
        } else if (std::strcmp(argv[i], "--no-plot") == 0) {
            opt.make_plot = false;
        } else {
            throw std::runtime_error(std::string("unknown option: ") + argv[i]);
        }
    }
    return opt;
}

void save_csv(const std::string& path, const std::vector<pr::Trace>& traces) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to open " + path);
    }
    out << "algorithm,iter,time_sec,relative_error,objective,grad_norm,cg_iters\n";
    for (const auto& trace : traces) {
        for (const auto& p : trace.points) {
            out << trace.name << ','
                << p.iter << ','
                << p.time_sec << ','
                << p.relative_error << ','
                << p.objective << ','
                << p.grad_norm << ','
                << p.cg_iters << '\n';
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const pr::Options opt = parse_args(argc, argv);
        std::filesystem::create_directories(opt.output_dir);

        int device = 0;
        PR_CUDA(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        PR_CUDA(cudaGetDeviceProperties(&prop, device));
        std::cout << "CUDA device " << device << ": " << prop.name << std::endl;
        std::cout << "n=" << opt.n
                  << " L=" << opt.L
                  << " m=" << static_cast<size_t>(opt.n) * opt.L
                  << " ilm_iters=" << opt.ilm_iters
                  << " wf_iters=" << opt.wf_iters
                  << " cg_iters=" << opt.cg_iters << std::endl;

        std::cout << "Generating random signal and coded diffraction masks..." << std::endl;
        const auto x_true = pr::generate_random_signal(opt.n, opt.seed);
        const auto masks = pr::generate_masks(opt.L, opt.n, opt.seed + 1);
        const auto x0 = pr::make_initial_guess(x_true, opt.init_noise, opt.seed + 2);

        pr::DeviceData data;
        pr::allocate_device(data, opt.n, opt.L);
        pr::upload_problem(data, x_true, masks);
        pr::generate_measurements(data);

        pr::Complex* d_x0 = nullptr;
        PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_x0),
                           static_cast<size_t>(opt.n) * sizeof(pr::Complex)));
        PR_CUDA(cudaMemcpy(d_x0,
                           x0.data(),
                           x0.size() * sizeof(pr::Complex),
                           cudaMemcpyHostToDevice));

        std::vector<pr::Trace> traces;
        traces.push_back(pr::run_ilm1(data, opt, d_x0));
        traces.push_back(pr::run_ilm2(data, opt, d_x0));
        traces.push_back(pr::run_wf(data, opt, d_x0));

        const std::string csv_path = opt.output_dir + "/convergence.csv";
        save_csv(csv_path, traces);
        std::cout << "Wrote " << csv_path << std::endl;

        if (opt.make_plot) {
            const std::string png_path = opt.output_dir + "/convergence.png";
            const std::string command = std::string("python3 \"") + PR_SOURCE_DIR +
                                        "/plot.py\" --input \"" + csv_path +
                                        "\" --output \"" + png_path + "\"";
            const int rc = std::system(command.c_str());
            if (rc == 0) {
                std::cout << "Wrote " << png_path << std::endl;
            } else {
                std::cerr << "Plot command failed; run plot.py manually after installing matplotlib."
                          << std::endl;
            }
        }

        PR_CUDA(cudaFree(d_x0));
        pr::free_device(data);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
}
