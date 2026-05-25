#include "phase_retrieval.h"

#include <chrono>
#include <cmath>
#include <iostream>

namespace pr {
namespace {

struct DeviceVector {
    Complex* ptr = nullptr;
    int n = 0;

    explicit DeviceVector(int count) : n(count) {
        PR_CUDA(cudaMalloc(reinterpret_cast<void**>(&ptr), static_cast<size_t>(n) * sizeof(Complex)));
    }

    ~DeviceVector() {
        if (ptr) {
            cudaFree(ptr);
        }
    }

    DeviceVector(const DeviceVector&) = delete;
    DeviceVector& operator=(const DeviceVector&) = delete;
};

double lm_lambda(double f, double x_norm, int n) {
    const double threshold = (x_norm * x_norm) / (900.0 * static_cast<double>(n));
    if (f >= threshold) {
        return 70000.0 * static_cast<double>(n) * std::sqrt(static_cast<double>(n) * f);
    }
    return std::sqrt(std::max(f, 0.0));
}

int cg_solve(DeviceData& data,
             const Options& opt,
             const Complex* d_grad,
             double lambda,
             double eta,
             double grad_norm,
             Complex* d_step,
             Complex* d_r,
             Complex* d_p,
             Complex* d_Ap) {
    const int n = data.n;
    device_set_zero(d_step, n);
    device_copy(data, d_grad, d_r, n);
    device_scal(data, -1.0, d_r, n);
    device_copy(data, d_r, d_p, n);

    double rr = device_real_inner(data, d_r, d_r, n);
    const double target = std::max(opt.cg_floor, eta * grad_norm);
    const double target2 = target * target;
    int iter = 0;

    while (rr > target2 && iter < opt.cg_iters) {
        gauss_newton_matvec(data, d_p, d_Ap, lambda);
        const double pAp = device_real_inner(data, d_p, d_Ap, n);
        if (!(pAp > 0.0) || !std::isfinite(pAp)) {
            break;
        }

        const double alpha = rr / pAp;
        device_axpy(data, alpha, d_p, d_step, n);
        device_axpy(data, -alpha, d_Ap, d_r, n);

        const double rr_new = device_real_inner(data, d_r, d_r, n);
        if (rr_new <= target2) {
            rr = rr_new;
            ++iter;
            break;
        }

        const double beta = rr_new / std::max(rr, 1e-300);
        device_scal(data, beta, d_p, n);
        device_axpy(data, 1.0, d_r, d_p, n);

        rr = rr_new;
        ++iter;
    }
    return iter;
}

Trace run_ilm(DeviceData& data, const Options& opt, const Complex* d_x0, bool adaptive_eta) {
    Trace trace;
    trace.name = adaptive_eta ? "ILM2" : "ILM1";

    DeviceVector x(data.n);
    DeviceVector grad(data.n);
    DeviceVector step(data.n);
    DeviceVector r(data.n);
    DeviceVector p(data.n);
    DeviceVector Ap(data.n);
    device_copy(data, d_x0, x.ptr, data.n);

    const auto start = std::chrono::steady_clock::now();
    for (int k = 0; k <= opt.ilm_iters; ++k) {
        const double f = objective_and_gradient(data, x.ptr, grad.ptr);
        const double grad_norm = device_norm(data, grad.ptr, data.n);
        const double rel = relative_error(data, x.ptr);
        const auto now = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(now - start).count();

        TracePoint point;
        point.iter = k;
        point.time_sec = sec;
        point.relative_error = rel;
        point.objective = f;
        point.grad_norm = grad_norm;
        point.cg_iters = 0;
        trace.points.push_back(point);

        std::cout << trace.name << " iter " << k
                  << " f=" << f
                  << " rel=" << rel
                  << " |g|=" << grad_norm << std::endl;

        if (k == opt.ilm_iters || rel <= opt.rel_tol || grad_norm <= opt.cg_floor) {
            break;
        }

        const double x_norm = device_norm(data, x.ptr, data.n);
        const double lambda = lm_lambda(f, x_norm, data.n);
        const double eta = adaptive_eta ? std::min(0.1, grad_norm) : 0.1;
        const int cg_iters = cg_solve(data,
                                      opt,
                                      grad.ptr,
                                      lambda,
                                      eta,
                                      grad_norm,
                                      step.ptr,
                                      r.ptr,
                                      p.ptr,
                                      Ap.ptr);
        trace.points.back().cg_iters = cg_iters;
        device_axpy(data, 1.0, step.ptr, x.ptr, data.n);
    }
    return trace;
}

}  // namespace

Trace run_ilm1(DeviceData& data, const Options& opt, const Complex* d_x0) {
    return run_ilm(data, opt, d_x0, false);
}

Trace run_ilm2(DeviceData& data, const Options& opt, const Complex* d_x0) {
    return run_ilm(data, opt, d_x0, true);
}

}  // namespace pr
