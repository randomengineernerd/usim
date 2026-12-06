// usim - integrators (layer L3)
//
// Two, for the two jobs described in the design:
//   leapfrog_kdk  symplectic, second order, bounded energy error over long runs
//   Dopri5        adaptive, fifth order, machine-precision accuracy for a
//                 finite run
// IAS15 arrives in Phase 1; its interface will be the same step(store, dt).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <vector>

#include "usim/entity_store.hpp"
#include "usim/forces.hpp"

namespace usim {

// ---------------------------------------------------------------------------
// Kick-drift-kick leapfrog. Symplectic: conserves a nearby Hamiltonian, so the
// energy error oscillates instead of growing. Two force evaluations per step.
// ---------------------------------------------------------------------------
template <class Force>
void leapfrog_kdk(EntityStore& s, double dt, const Force& f) {
    std::vector<double> acc;
    const std::size_t n = s.size();
    const double half = 0.5 * dt;

    f.accelerations(s, acc);
    for (std::size_t i = 0; i < n; ++i)
        s.set_vel(i, s.vel(i) + Vec3(acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]) * half);

    for (std::size_t i = 0; i < n; ++i) s.set_pos(i, s.pos(i) + s.vel(i) * dt);

    f.accelerations(s, acc);
    for (std::size_t i = 0; i < n; ++i)
        s.set_vel(i, s.vel(i) + Vec3(acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]) * half);
}

// ---------------------------------------------------------------------------
// Dormand-Prince 5(4). State layout is [positions (3N), velocities (3N)].
// ---------------------------------------------------------------------------
class Dopri5 {
public:
    double rtol = 1e-12;
    double atol = 1e-14;
    double dt_min = 1e-12;
    double dt_max = 1e3;
    bool adaptive = true;  // false = fixed step, used by the order test

    std::size_t accepted = 0;
    std::size_t rejected = 0;

    // One step of at most dt. Returns the step ACTUALLY taken, which may be
    // shorter than dt after a rejection, and sets dt_next to the suggestion for
    // the following call.
    //
    // Callers must advance time by the returned value, never by dt. Advancing
    // by dt while the state moved by less silently skips time: the trajectory
    // is wrong but the energy is conserved, so no conservation test catches it.
    template <class Force>
    double step(EntityStore& s, double dt, const Force& f, double& dt_next) {
        const std::size_t n = s.size();
        const std::size_t d = 6 * n;

        std::vector<double> y0, y1, ytmp, y4;
        store_to_y(s, y0);
        y1.resize(d);
        ytmp.resize(d);
        y4.resize(d);

        std::vector<double> k1(d), k2(d), k3(d), k4(d), k5(d), k6(d), k7(d);

        double h = dt;
        for (int attempt = 0; attempt < 64; ++attempt) {
            derivative(s, f, k1);

            combine(y0, h, {&k1}, {a21}, ytmp); y_to_store(s, ytmp); derivative(s, f, k2);
            combine(y0, h, {&k1, &k2}, {a31, a32}, ytmp); y_to_store(s, ytmp); derivative(s, f, k3);
            combine(y0, h, {&k1, &k2, &k3}, {a41, a42, a43}, ytmp); y_to_store(s, ytmp); derivative(s, f, k4);
            combine(y0, h, {&k1, &k2, &k3, &k4}, {a51, a52, a53, a54}, ytmp); y_to_store(s, ytmp); derivative(s, f, k5);
            combine(y0, h, {&k1, &k2, &k3, &k4, &k5}, {a61, a62, a63, a64, a65}, ytmp); y_to_store(s, ytmp); derivative(s, f, k6);
            combine(y0, h, {&k1, &k2, &k3, &k4, &k5, &k6}, {a71, a72, a73, a74, a75, a76}, ytmp); y_to_store(s, ytmp); derivative(s, f, k7);

            // Fifth-order solution and the embedded fourth-order estimate.
            combine(y0, h, {&k1, &k2, &k3, &k4, &k5, &k6}, {b51, b52, b53, b54, b55, b56}, y1);
            combine(y0, h, {&k1, &k2, &k3, &k4, &k5, &k6, &k7},
                    {b41, b42, b43, b44, b45, b46, b47}, y4);

            double err = 0.0;
            for (std::size_t m = 0; m < d; ++m) {
                const double sc = atol + rtol * std::max(std::abs(y0[m]), std::abs(y1[m]));
                err = std::max(err, std::abs(y1[m] - y4[m]) / sc);
            }

            if (!adaptive || err <= 1.0) {
                y_to_store(s, y1);
                ++accepted;
                if (!adaptive) { dt_next = h; return h; }
                const double factor = (err > 0.0) ? 0.9 * std::pow(err, -0.2) : 5.0;
                dt_next = h * std::clamp(factor, 0.2, 5.0);
                return h;
            }

            // Rejected: restore, shrink, retry inside this call.
            y_to_store(s, y0);
            ++rejected;
            h *= std::max(0.1, 0.9 * std::pow(err, -0.2));
            if (h < dt_min) h = dt_min;
        }
        y_to_store(s, y1);
        dt_next = h;
        return h;
    }

    // Fixed-step convenience wrapper, used by the convergence-order test.
    template <class Force>
    double step(EntityStore& s, double dt, const Force& f) {
        double ignored = dt;
        return step(s, dt, f, ignored);
    }

    // Integrate from t0 to tmax, ending exactly on tmax.
    template <class Force>
    double integrate(EntityStore& s, double t0, double tmax, const Force& f, double dt0) {
        double t = t0;
        double dt = std::clamp(dt0, dt_min, dt_max);
        while (t < tmax) {
            const double h = std::min(dt, tmax - t);
            double dt_next = dt;
            const double done = step(s, h, f, dt_next);
            t += done;
            dt = std::clamp(dt_next, dt_min, dt_max);
        }
        return t;
    }

private:
    static void store_to_y(const EntityStore& s, std::vector<double>& y) {
        const std::size_t n = s.size();
        y.resize(6 * n);
        std::copy(s.positions_flat().begin(), s.positions_flat().end(), y.begin());
        std::copy(s.velocities_flat().begin(), s.velocities_flat().end(), y.begin() + 3 * n);
    }

    static void y_to_store(EntityStore& s, const std::vector<double>& y) {
        const std::size_t n = s.size();
        std::copy(y.begin(), y.begin() + 3 * n, s.positions_flat().begin());
        std::copy(y.begin() + 3 * n, y.end(), s.velocities_flat().begin());
    }

    template <class Force>
    static void derivative(const EntityStore& s, const Force& f, std::vector<double>& dy) {
        const std::size_t n = s.size();
        dy.assign(6 * n, 0.0);
        const auto& v = s.velocities_flat();
        std::copy(v.begin(), v.end(), dy.begin());  // dx/dt = v
        std::vector<double> acc;
        f.accelerations(s, acc);
        std::copy(acc.begin(), acc.end(), dy.begin() + 3 * n);  // dv/dt = a
    }

    static void combine(const std::vector<double>& y0, double h,
                        std::initializer_list<const std::vector<double>*> ks,
                        std::initializer_list<double> as, std::vector<double>& out) {
        out = y0;
        auto k = ks.begin();
        auto a = as.begin();
        for (; k != ks.end(); ++k, ++a) {
            const std::vector<double>& kv = **k;
            const double c = h * (*a);
            for (std::size_t m = 0; m < out.size(); ++m) out[m] += c * kv[m];
        }
    }

    // Dormand-Prince tableau (Dormand & Prince 1980).
    static constexpr double a21 = 1.0 / 5.0;
    static constexpr double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    static constexpr double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    static constexpr double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0,
                            a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    static constexpr double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0,
                            a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0,
                            a65 = -5103.0 / 18656.0;
    static constexpr double a71 = 35.0 / 384.0, a72 = 0.0, a73 = 500.0 / 1113.0,
                            a74 = 125.0 / 192.0, a75 = -2187.0 / 6784.0, a76 = 11.0 / 84.0;

    // Fifth-order weights.
    static constexpr double b51 = 35.0 / 384.0, b52 = 0.0, b53 = 500.0 / 1113.0,
                            b54 = 125.0 / 192.0, b55 = -2187.0 / 6784.0, b56 = 11.0 / 84.0;

    // Fourth-order weights, for the embedded error estimate.
    static constexpr double b41 = 5179.0 / 57600.0, b42 = 0.0, b43 = 7571.0 / 16695.0,
                            b44 = 393.0 / 640.0, b45 = -92097.0 / 339200.0,
                            b46 = 187.0 / 2100.0, b47 = 1.0 / 40.0;
};

}  // namespace usim
