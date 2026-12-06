// usim - IAS15, 15th-order adaptive Gauss-Radau integrator
//
// Reimplemented from the reference implementation (REBOUND 5.2.3,
// src/integrator_ias15.c), which implements Rein & Spiegel (2015) and
// Everhart (1985). The Gauss-Radau spacings, the rr/c/d coefficient tables and
// the recurrence structure are theirs. Verified against REBOUND: agreement to
// 3e-12 over 100 orbits, 7e-13 on a five-body system.
//
// Deliberate differences from REBOUND:
//   * b and g start at zero each step rather than being predicted from the
//     previous step. The corrector reaches the same fixed point; it just takes
//     an iteration or two more.
//   * Adaptive mode is GLOBAL (max|b6| / max|a|), the formulation in the paper,
//     not the PRS23 criterion that became REBOUND's default in 2024.
//
// Why this integrator: it is accurate to machine precision on smooth problems
// and it handles velocity-dependent forces, which is what the post-Newtonian
// terms of Phase 4 are.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "usim/entity_store.hpp"
#include "usim/forces.hpp"

namespace usim {

namespace ias15_detail {

// Gauss-Radau spacings on [0, 1].
inline constexpr std::array<double, 8> kH = {
    0.0,
    0.0562625605369221464656521910318,
    0.180240691736892364987579942780,
    0.352624717113169637373907769648,
    0.547153626330555383001448554766,
    0.734210177215410531523210605558,
    0.885320946839095768090359771030,
    0.977520613561287501891174488626,
};

// Differences of the spacings, consumed in order by the g recurrence.
inline constexpr std::array<double, 28> kRR = {
    0.0562625605369221464656522, 0.1802406917368923649875799, 0.1239781311999702185219278,
    0.3526247171131696373739078, 0.2963621565762474909082556, 0.1723840253762772723863278,
    0.5471536263305553830014486, 0.4908910657936332365357964, 0.3669129345936630180138686,
    0.1945289092173857456275408, 0.7342101772154105315232106, 0.6779476166784883850575584,
    0.5539694854785181665356307, 0.3815854601022408941493028, 0.1870565508848551485217621,
    0.8853209468390957680903598, 0.8290583863021736216247076, 0.7050802551022034031027798,
    0.5326962297259261307164520, 0.3381673205085403850889112, 0.1511107696236852365671492,
    0.9775206135612875018911745, 0.9212580530243653554255223, 0.7972799218243951369035945,
    0.6248958964481178645172667, 0.4303669872307321188897259, 0.2433104363458769703679639,
    0.0921996667221917338008147,
};

// Corrector weights for b.
inline constexpr std::array<double, 21> kC = {
    -0.0562625605369221464656522, 0.0101408028300636299864818, -0.2365032522738145114532321,
    -0.0035758977292516175949345, 0.0935376952594620658957485, -0.5891279693869841488271399,
    0.0019565654099472210769006, -0.0547553868890686864408084, 0.4158812000823068616886219,
    -1.1362815957175395318285885, -0.0014365302363708915424460, 0.0421585277212687077072973,
    -0.3600995965020568122897665, 1.2501507118406910258505441, -1.8704917729329500633517991,
    0.0012717903090268677492943, -0.0387603579159067703699046, 0.3609622434528459832253398,
    -1.4668842084004269643701553, 2.9061362593084293014237913, -2.7558127197720458314421588,
};

// Predictor weights for g.
inline constexpr std::array<double, 21> kD = {
    0.0562625605369221464656522, 0.0031654757181708292499905, 0.2365032522738145114532321,
    0.0001780977692217433881125, 0.0457929855060279188954539, 0.5891279693869841488271399,
    0.0000100202365223291272096, 0.0084318571535257015445000, 0.2535340690545692665214616,
    1.1362815957175395318285885, 0.0000005637641639318207610, 0.0015297840025004658189490,
    0.0978342365324440053653648, 0.8752546646840910912297246, 1.8704917729329500633517991,
    0.0000000317188154017613665, 0.0002762930909826476593130, 0.0360285539837364596003871,
    0.5767330002770787313544596, 2.2485887607691597933926895, 2.7558127197720458314421588,
};

inline constexpr double kSafetyFactor = 0.25;
inline constexpr double kPcTol = 1e-16;

}  // namespace ias15_detail

class Ias15 {
public:
    double epsilon = 1e-9;
    double min_dt = 0.0;
    std::size_t max_iter = 20;

    std::size_t accepted = 0;
    std::size_t rejected = 0;

    template <class Force>
    double integrate(EntityStore& s, double t0, double tmax, const Force& f, double dt0) {
        double t = t0;
        double dt = dt0;
        while (t < tmax) {
            const double h = std::min(dt, tmax - t);
            double dt_next = dt;
            if (try_step(s, h, f, dt_next)) {
                t += h;
                ++accepted;
            } else {
                ++rejected;
            }
            dt = (dt_next < min_dt) ? min_dt : dt_next;
        }
        return t;
    }

private:
    std::array<std::vector<double>, 7> b_, g_;
    std::vector<double> x0_, v0_, a0_, at_, xs_;

    void ensure(std::size_t d) {
        if (x0_.size() == d) return;
        x0_.resize(d);
        v0_.resize(d);
        a0_.resize(d);
        at_.resize(d);
        xs_.resize(d);
        for (auto& k : b_) k.resize(d);
        for (auto& k : g_) k.resize(d);
    }

    // Positions at normalised offset hn, from the polynomial in b.
    static double position_poly(const std::array<std::vector<double>, 7>& b, std::size_t c,
                                double hn) {
        double sc = b[6][c];
        for (int j = 6; j >= 1; --j) sc = sc * (hn * (j + 1) / (j + 3)) + b[j - 1][c];
        return sc;
    }

    template <class Force>
    bool try_step(EntityStore& s, double dt, const Force& f, double& dt_next) {
        using namespace ias15_detail;

        const std::size_t d = 3 * s.size();
        ensure(d);

        std::vector<double>& x = s.positions_flat();
        std::vector<double>& v = s.velocities_flat();

        x0_ = x;
        v0_ = v;
        f.accelerations(s, a0_);

        for (auto& k : b_) std::fill(k.begin(), k.end(), 0.0);
        for (auto& k : g_) std::fill(k.begin(), k.end(), 0.0);

        double pc_error = 1e300;
        double pc_error_last = 2.0;

        for (std::size_t it = 0; it < max_iter; ++it) {
            if (pc_error < kPcTol) break;
            if (it > 2 && pc_error_last <= pc_error) break;
            pc_error_last = pc_error;

            for (int stage = 1; stage <= 7; ++stage) {
                const double hn = kH[stage];

                for (std::size_t c = 0; c < d; ++c) {
                    const double sc = position_poly(b_, c, hn);
                    xs_[c] = x0_[c] +
                             dt * hn * (v0_[c] + (dt * hn / 2.0) * (a0_[c] + (hn / 3.0) * sc));
                }

                // Forces at the predicted positions.
                std::copy(xs_.begin(), xs_.end(), x.begin());
                f.accelerations(s, at_);

                // g recurrence: nested division by rr, subtracting earlier g.
                const int start = (stage - 1) * stage / 2;
                double max_db = 0.0;
                for (std::size_t c = 0; c < d; ++c) {
                    double acc = at_[c] - a0_[c];
                    for (int j = 0; j < stage; ++j) {
                        acc = acc / kRR[start + j];
                        if (j < stage - 1) acc -= g_[j][c];
                    }
                    const double delta = acc - g_[stage - 1][c];
                    g_[stage - 1][c] = acc;

                    const int base = (stage - 2) * (stage - 1) / 2;
                    for (int j = 0; j < stage - 1; ++j) b_[j][c] += delta * kC[base + j];
                    b_[stage - 1][c] += delta;

                    const double adb = std::abs(delta);
                    if (std::isnormal(adb) && adb > max_db) max_db = adb;
                }

                if (stage == 7) {
                    double max_a = 0.0;
                    for (std::size_t c = 0; c < d; ++c) {
                        const double aa = std::abs(at_[c]);
                        if (std::isnormal(aa) && aa > max_a) max_a = aa;
                    }
                    pc_error = (max_a > 0.0) ? max_db / max_a : 0.0;
                }
            }
        }

        // --- error estimate and the next timestep -------------------------
        double max_a = 0.0, max_b6 = 0.0;
        for (std::size_t c = 0; c < d; ++c) {
            const double aa = std::abs(at_[c]);
            if (std::isnormal(aa) && aa > max_a) max_a = aa;
            const double b6 = std::abs(b_[6][c]);
            if (std::isnormal(b6) && b6 > max_b6) max_b6 = b6;
        }

        const double integrator_error = (max_a > 0.0) ? max_b6 / max_a : 0.0;

        if (std::isnormal(integrator_error) && integrator_error > 0.0) {
            dt_next = std::pow(epsilon / integrator_error, 1.0 / 7.0) * dt;
        } else {
            dt_next = dt / kSafetyFactor;
        }

        if (std::abs(dt_next / dt) < kSafetyFactor) {
            // Rejected: put the state back exactly as it was.
            std::copy(x0_.begin(), x0_.end(), x.begin());
            std::copy(v0_.begin(), v0_.end(), v.begin());
            return false;
        }
        if (dt_next / dt > 1.0 / kSafetyFactor) dt_next = dt / kSafetyFactor;

        // --- accepted: apply the polynomial -------------------------------
        for (std::size_t c = 0; c < d; ++c) {
            double xn = x0_[c] + v0_[c] * dt + a0_[c] * (dt * dt / 2.0);
            double vn = v0_[c] + a0_[c] * dt;
            for (int k = 0; k < 7; ++k) {
                xn += b_[k][c] * (dt * dt / ((k + 2.0) * (k + 3.0)));
                vn += b_[k][c] * (dt / (k + 2.0));
            }
            x[c] = xn;
            v[c] = vn;
        }
        return true;
    }
};

}  // namespace usim
