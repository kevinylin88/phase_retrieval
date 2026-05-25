#include "phase_retrieval.h"

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <cmath>
#include <random>

namespace pr {
namespace {

constexpr int kThreads = 256;

__host__ __device__ inline Complex cadd(Complex a, Complex b) {
    return make_cuDoubleComplex(a.x + b.x, a.y + b.y);
}

__host__ __device__ inline Complex cmul(Complex a, Complex b) {
    return make_cuDoubleComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__host__ __device__ inline Complex cconj(Complex a) {
    return make_cuDoubleComplex(a.x, -a.y);
}

__host__ __device__ inline Complex cscale(Complex a, double s) {
    return make_cuDoubleComplex(s * a.x, s * a.y);
}

__global__ void masked_signal_kernel(const Complex* x,
                                     const Complex* masks,
                                     Complex* spectrum,
                                     int n,
                                     size_t total) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int t = static_cast<int>(idx % n);
    spectrum[idx] = cmul(x[t], cconj(masks[idx]));
}

__global__ void measurements_kernel(const Complex* z, double* b, size_t total) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const double re = z[idx].x;
    const double im = z[idx].y;
    b[idx] = re * re + im * im;
}

__global__ void residual_kernel(const Complex* z,
                                const double* b,
                                double* residual,
                                double* obj_terms,
                                size_t total) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const double re = z[idx].x;
    const double im = z[idx].y;
    const double r = re * re + im * im - b[idx];
    residual[idx] = r;
    obj_terms[idx] = 0.5 * r * r;
}

__global__ void gradient_spectrum_kernel(const Complex* z,
                                         const double* residual,
                                         Complex* work,
                                         size_t total) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    work[idx] = cscale(z[idx], residual[idx]);
}

__global__ void adjoint_sum_kernel(const Complex* masks,
                                   const Complex* work,
                                   Complex* out,
                                   int n,
                                   int L) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) {
        return;
    }
    Complex acc = make_cuDoubleComplex(0.0, 0.0);
    for (int l = 0; l < L; ++l) {
        const size_t idx = static_cast<size_t>(l) * n + t;
        acc = cadd(acc, cmul(masks[idx], work[idx]));
    }
    out[t] = acc;
}

__global__ void gn_spectrum_kernel(const Complex* z, Complex* q, size_t total) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const Complex zi = z[idx];
    const Complex qi = q[idx];
    const double absz2 = zi.x * zi.x + zi.y * zi.y;
    const Complex z2 = cmul(zi, zi);
    q[idx] = cadd(cscale(qi, absz2), cmul(z2, cconj(qi)));
}

__global__ void adjoint_sum_lambda_kernel(const Complex* masks,
                                          const Complex* work,
                                          const Complex* direction,
                                          Complex* out,
                                          double lambda,
                                          int n,
                                          int L) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) {
        return;
    }
    Complex acc = make_cuDoubleComplex(0.0, 0.0);
    for (int l = 0; l < L; ++l) {
        const size_t idx = static_cast<size_t>(l) * n + t;
        acc = cadd(acc, cmul(masks[idx], work[idx]));
    }
    out[t] = cadd(acc, cscale(direction[t], lambda));
}

__global__ void zero_kernel(Complex* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = make_cuDoubleComplex(0.0, 0.0);
    }
}

void launch_forward(DeviceData& data, const Complex* d_x, Complex* d_spectrum) {
    const int blocks = static_cast<int>((data.total + kThreads - 1) / kThreads);
    masked_signal_kernel<<<blocks, kThreads>>>(d_x, data.d_masks, d_spectrum, data.n, data.total);
    PR_CUDA(cudaGetLastError());
    PR_CUFFT(cufftExecZ2Z(data.fft_plan,
                          reinterpret_cast<cufftDoubleComplex*>(d_spectrum),
                          reinterpret_cast<cufftDoubleComplex*>(d_spectrum),
                          CUFFT_FORWARD));
}

double reduce_objective(DeviceData& data) {
    auto begin = thrust::device_pointer_cast(data.d_obj_terms);
    auto end = begin + data.total;
    return thrust::reduce(thrust::cuda::par, begin, end, 0.0, thrust::plus<double>());
}

}  // namespace

std::vector<Complex> generate_random_signal(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> mag_dist(0.0, 1.0);
    std::uniform_real_distribution<double> phase_dist(0.0, 2.0 * std::acos(-1.0));

    std::vector<Complex> x(n);
    for (int i = 0; i < n; ++i) {
        const double mag = mag_dist(rng);
        const double phase = phase_dist(rng);
        x[i] = make_cuDoubleComplex(mag * std::cos(phase), mag * std::sin(phase));
    }
    return x;
}

std::vector<Complex> generate_masks(int L, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> c1_dist(0, 3);
    std::bernoulli_distribution c2_dist(0.8);

    std::vector<Complex> masks(static_cast<size_t>(L) * n);
    for (int l = 0; l < L; ++l) {
        for (int t = 0; t < n; ++t) {
            Complex c1;
            switch (c1_dist(rng)) {
                case 0:
                    c1 = make_cuDoubleComplex(1.0, 0.0);
                    break;
                case 1:
                    c1 = make_cuDoubleComplex(-1.0, 0.0);
                    break;
                case 2:
                    c1 = make_cuDoubleComplex(0.0, 1.0);
                    break;
                default:
                    c1 = make_cuDoubleComplex(0.0, -1.0);
                    break;
            }
            const double c2 = c2_dist(rng) ? std::sqrt(2.0) / 2.0 : std::sqrt(3.0);
            masks[static_cast<size_t>(l) * n + t] = cscale(c1, c2);
        }
    }
    return masks;
}

std::vector<Complex> make_initial_guess(const std::vector<Complex>& x_true,
                                        double noise_level,
                                        unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> phase_dist(0.0, 2.0 * std::acos(-1.0));

    const double phase = phase_dist(rng);
    const Complex global_phase = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
    std::vector<Complex> x0(x_true.size());

    double true_norm2 = 0.0;
    double guess_norm2 = 0.0;
    for (size_t i = 0; i < x_true.size(); ++i) {
        const Complex noisy = make_cuDoubleComplex(noise_level * normal(rng),
                                                   noise_level * normal(rng));
        x0[i] = cadd(cmul(x_true[i], global_phase), noisy);
        true_norm2 += x_true[i].x * x_true[i].x + x_true[i].y * x_true[i].y;
        guess_norm2 += x0[i].x * x0[i].x + x0[i].y * x0[i].y;
    }

    const double scale = std::sqrt(true_norm2 / std::max(guess_norm2, 1e-300));
    for (Complex& v : x0) {
        v = cscale(v, scale);
    }
    return x0;
}

void allocate_device(DeviceData& data, int n, int L) {
    data.n = n;
    data.L = L;
    data.total = static_cast<size_t>(n) * L;

    PR_CUBLAS(cublasCreate(&data.blas));
    PR_CUFFT(cufftPlan1d(&data.fft_plan, n, CUFFT_Z2Z, L));

    PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&data.d_masks), data.total * sizeof(Complex)));
    PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&data.d_x_true), static_cast<size_t>(n) * sizeof(Complex)));
    PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&data.d_z), data.total * sizeof(Complex)));
    PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&data.d_work), data.total * sizeof(Complex)));
    PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&data.d_b), data.total * sizeof(double)));
    PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&data.d_residual), data.total * sizeof(double)));
    PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&data.d_obj_terms), data.total * sizeof(double)));
}

void free_device(DeviceData& data) {
    if (data.d_obj_terms) PR_CUDA(cudaFree(data.d_obj_terms));
    if (data.d_residual) PR_CUDA(cudaFree(data.d_residual));
    if (data.d_b) PR_CUDA(cudaFree(data.d_b));
    if (data.d_work) PR_CUDA(cudaFree(data.d_work));
    if (data.d_z) PR_CUDA(cudaFree(data.d_z));
    if (data.d_x_true) PR_CUDA(cudaFree(data.d_x_true));
    if (data.d_masks) PR_CUDA(cudaFree(data.d_masks));
    if (data.fft_plan) PR_CUFFT(cufftDestroy(data.fft_plan));
    if (data.blas) PR_CUBLAS(cublasDestroy(data.blas));
    data = DeviceData{};
}

void upload_problem(DeviceData& data,
                    const std::vector<Complex>& x_true,
                    const std::vector<Complex>& masks) {
    if (static_cast<int>(x_true.size()) != data.n || masks.size() != data.total) {
        throw std::runtime_error("host problem size does not match device allocation");
    }
    PR_CUDA(cudaMemcpy(data.d_x_true,
                       x_true.data(),
                       x_true.size() * sizeof(Complex),
                       cudaMemcpyHostToDevice));
    PR_CUDA(cudaMemcpy(data.d_masks,
                       masks.data(),
                       masks.size() * sizeof(Complex),
                       cudaMemcpyHostToDevice));
}

void generate_measurements(DeviceData& data) {
    launch_forward(data, data.d_x_true, data.d_z);
    const int blocks = static_cast<int>((data.total + kThreads - 1) / kThreads);
    measurements_kernel<<<blocks, kThreads>>>(data.d_z, data.d_b, data.total);
    PR_CUDA(cudaGetLastError());
    PR_CUDA(cudaDeviceSynchronize());
}

double objective_only(DeviceData& data, const Complex* d_x) {
    launch_forward(data, d_x, data.d_z);
    const int blocks = static_cast<int>((data.total + kThreads - 1) / kThreads);
    residual_kernel<<<blocks, kThreads>>>(data.d_z,
                                          data.d_b,
                                          data.d_residual,
                                          data.d_obj_terms,
                                          data.total);
    PR_CUDA(cudaGetLastError());
    return reduce_objective(data);
}

double objective_and_gradient(DeviceData& data, const Complex* d_x, Complex* d_grad) {
    const double f = objective_only(data, d_x);

    const int total_blocks = static_cast<int>((data.total + kThreads - 1) / kThreads);
    gradient_spectrum_kernel<<<total_blocks, kThreads>>>(data.d_z,
                                                         data.d_residual,
                                                         data.d_work,
                                                         data.total);
    PR_CUDA(cudaGetLastError());
    PR_CUFFT(cufftExecZ2Z(data.fft_plan,
                          reinterpret_cast<cufftDoubleComplex*>(data.d_work),
                          reinterpret_cast<cufftDoubleComplex*>(data.d_work),
                          CUFFT_INVERSE));

    const int n_blocks = (data.n + kThreads - 1) / kThreads;
    adjoint_sum_kernel<<<n_blocks, kThreads>>>(data.d_masks,
                                               data.d_work,
                                               d_grad,
                                               data.n,
                                               data.L);
    PR_CUDA(cudaGetLastError());
    return f;
}

void gauss_newton_matvec(DeviceData& data,
                         const Complex* d_direction,
                         Complex* d_out,
                         double lambda) {
    launch_forward(data, d_direction, data.d_work);

    const int total_blocks = static_cast<int>((data.total + kThreads - 1) / kThreads);
    gn_spectrum_kernel<<<total_blocks, kThreads>>>(data.d_z, data.d_work, data.total);
    PR_CUDA(cudaGetLastError());

    PR_CUFFT(cufftExecZ2Z(data.fft_plan,
                          reinterpret_cast<cufftDoubleComplex*>(data.d_work),
                          reinterpret_cast<cufftDoubleComplex*>(data.d_work),
                          CUFFT_INVERSE));

    const int n_blocks = (data.n + kThreads - 1) / kThreads;
    adjoint_sum_lambda_kernel<<<n_blocks, kThreads>>>(data.d_masks,
                                                      data.d_work,
                                                      d_direction,
                                                      d_out,
                                                      lambda,
                                                      data.n,
                                                      data.L);
    PR_CUDA(cudaGetLastError());
}

void device_copy(DeviceData& data, const Complex* src, Complex* dst, int n) {
    PR_CUBLAS(cublasZcopy(data.blas, n, src, 1, dst, 1));
}

void device_set_zero(Complex* dst, int n) {
    const int blocks = (n + kThreads - 1) / kThreads;
    zero_kernel<<<blocks, kThreads>>>(dst, n);
    PR_CUDA(cudaGetLastError());
}

void device_axpy(DeviceData& data, double alpha, const Complex* x, Complex* y, int n) {
    const Complex a = make_cuDoubleComplex(alpha, 0.0);
    PR_CUBLAS(cublasZaxpy(data.blas, n, &a, x, 1, y, 1));
}

void device_scal(DeviceData& data, double alpha, Complex* x, int n) {
    const Complex a = make_cuDoubleComplex(alpha, 0.0);
    PR_CUBLAS(cublasZscal(data.blas, n, &a, x, 1));
}

void device_add_scaled(DeviceData& data,
                       const Complex* base,
                       double alpha,
                       const Complex* direction,
                       Complex* out,
                       int n) {
    device_copy(data, base, out, n);
    device_axpy(data, alpha, direction, out, n);
}

double device_norm(DeviceData& data, const Complex* x, int n) {
    double result = 0.0;
    PR_CUBLAS(cublasDznrm2(data.blas, n, x, 1, &result));
    return result;
}

double device_real_inner(DeviceData& data, const Complex* x, const Complex* y, int n) {
    Complex result = make_cuDoubleComplex(0.0, 0.0);
    PR_CUBLAS(cublasZdotc(data.blas, n, x, 1, y, 1, &result));
    return result.x;
}

double relative_error(DeviceData& data, const Complex* d_x) {
    const double x_norm = device_norm(data, d_x, data.n);
    const double true_norm = device_norm(data, data.d_x_true, data.n);
    Complex dot = make_cuDoubleComplex(0.0, 0.0);
    PR_CUBLAS(cublasZdotc(data.blas, data.n, data.d_x_true, 1, d_x, 1, &dot));
    const double corr = std::hypot(dot.x, dot.y);
    const double err2 = std::max(0.0, x_norm * x_norm + true_norm * true_norm - 2.0 * corr);
    return std::sqrt(err2) / std::max(true_norm, 1e-300);
}

}  // namespace pr
