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

double default_wf_step(const DeviceData& data) {
    const double n = static_cast<double>(data.n);
    const double L = static_cast<double>(data.L);
    return 1.0 / std::max(1.0, 4.0 * L * n * n);
}

}  // namespace

Trace run_wf(DeviceData& data, const Options& opt, const Complex* d_x0) {
    Trace trace;
    trace.name = "WF";

    DeviceVector x(data.n);
    DeviceVector grad(data.n);
    DeviceVector trial(data.n);
    device_copy(data, d_x0, x.ptr, data.n);

    double step = opt.wf_step > 0.0 ? opt.wf_step : default_wf_step(data);
    const auto start = std::chrono::steady_clock::now();

    for (int k = 0; k <= opt.wf_iters; ++k) {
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
        trace.points.push_back(point);

        if (k % 10 == 0 || k == opt.wf_iters) {
            std::cout << "WF iter " << k
                      << " f=" << f
                      << " rel=" << rel
                      << " |g|=" << grad_norm
                      << " step=" << step << std::endl;
        }

        if (k == opt.wf_iters || rel <= opt.rel_tol || grad_norm <= opt.cg_floor) {
            break;
        }

        double accepted_step = step;
        double f_trial = f;
        const double armijo_rhs_scale = 1e-4 * grad_norm * grad_norm;
        bool accepted = false;
        for (int bt = 0; bt < 25; ++bt) {
            device_add_scaled(data, x.ptr, -accepted_step, grad.ptr, trial.ptr, data.n);
            f_trial = objective_only(data, trial.ptr);
            if (std::isfinite(f_trial) && f_trial <= f - accepted_step * armijo_rhs_scale) {
                accepted = true;
                break;
            }
            accepted_step *= 0.5;
        }

        if (!accepted) {
            device_add_scaled(data, x.ptr, -accepted_step, grad.ptr, trial.ptr, data.n);
        }
        device_copy(data, trial.ptr, x.ptr, data.n);
        step = accepted ? std::min(accepted_step * 1.15, step * 2.0) : accepted_step;
    }
    return trace;
}

}  // namespace pr
