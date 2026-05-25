#pragma once

#include <cublas_v2.h>
#include <cuComplex.h>
#include <cufft.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace pr {

using Complex = cuDoubleComplex;

inline void check_cuda(cudaError_t status, const char* expr, const char* file, int line) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 " CUDA error in " + expr + ": " +
                                 cudaGetErrorString(status));
    }
}

inline void check_cufft(cufftResult status, const char* expr, const char* file, int line) {
    if (status != CUFFT_SUCCESS) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 " cuFFT error in " + expr + ": code " +
                                 std::to_string(static_cast<int>(status)));
    }
}

inline void check_cublas(cublasStatus_t status, const char* expr, const char* file, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 " cuBLAS error in " + expr + ": code " +
                                 std::to_string(static_cast<int>(status)));
    }
}

#define PR_CUDA(expr) ::pr::check_cuda((expr), #expr, __FILE__, __LINE__)
#define PR_CUFFT(expr) ::pr::check_cufft((expr), #expr, __FILE__, __LINE__)
#define PR_CUBLAS(expr) ::pr::check_cublas((expr), #expr, __FILE__, __LINE__)

struct Options {
    int n = 1024;
    int L = 20;
    int ilm_iters = 15;
    int wf_iters = 200;
    int cg_iters = 50;
    double rel_tol = 1e-8;
    double cg_floor = 1e-12;
    double wf_step = 0.0;
    double init_noise = 0.35;
    unsigned seed = 1234;
    bool make_plot = true;
    std::string output_dir = "results";
};

struct TracePoint {
    int iter = 0;
    double time_sec = 0.0;
    double relative_error = 0.0;
    double objective = 0.0;
    double grad_norm = 0.0;
    int cg_iters = 0;
};

struct Trace {
    std::string name;
    std::vector<TracePoint> points;
};

struct DeviceData {
    int n = 0;
    int L = 0;
    size_t total = 0;
    cufftHandle fft_plan = 0;
    cublasHandle_t blas = nullptr;
    Complex* d_masks = nullptr;
    Complex* d_x_true = nullptr;
    Complex* d_z = nullptr;
    Complex* d_work = nullptr;
    double* d_b = nullptr;
    double* d_residual = nullptr;
    double* d_obj_terms = nullptr;
};

std::vector<Complex> generate_random_signal(int n, unsigned seed);
std::vector<Complex> generate_masks(int L, int n, unsigned seed);
std::vector<Complex> make_initial_guess(const std::vector<Complex>& x_true,
                                        double noise_level,
                                        unsigned seed);

void allocate_device(DeviceData& data, int n, int L);
void free_device(DeviceData& data);
void upload_problem(DeviceData& data,
                    const std::vector<Complex>& x_true,
                    const std::vector<Complex>& masks);
void generate_measurements(DeviceData& data);

double objective_only(DeviceData& data, const Complex* d_x);
double objective_and_gradient(DeviceData& data, const Complex* d_x, Complex* d_grad);
void gauss_newton_matvec(DeviceData& data,
                         const Complex* d_direction,
                         Complex* d_out,
                         double lambda);

void device_copy(DeviceData& data, const Complex* src, Complex* dst, int n);
void device_set_zero(Complex* dst, int n);
void device_axpy(DeviceData& data, double alpha, const Complex* x, Complex* y, int n);
void device_scal(DeviceData& data, double alpha, Complex* x, int n);
void device_add_scaled(DeviceData& data,
                       const Complex* base,
                       double alpha,
                       const Complex* direction,
                       Complex* out,
                       int n);
double device_norm(DeviceData& data, const Complex* x, int n);
double device_real_inner(DeviceData& data, const Complex* x, const Complex* y, int n);
double relative_error(DeviceData& data, const Complex* d_x);

Trace run_ilm1(DeviceData& data, const Options& opt, const Complex* d_x0);
Trace run_ilm2(DeviceData& data, const Options& opt, const Complex* d_x0);
Trace run_wf(DeviceData& data, const Options& opt, const Complex* d_x0);

}  // namespace pr
