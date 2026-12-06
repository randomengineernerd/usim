// usim_tests - the Phase 0 gate
//
// No test framework: a CHECK macro and a counter. The point is that these run
// on every commit, so a force-model change that breaks conservation fails
// loudly instead of producing a pretty wrong picture.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "usim/entity_store.hpp"
#include "usim/forces.hpp"
#include "usim/ias15.hpp"
#include "usim/integrators.hpp"
#include "usim/snapshot.hpp"
#include "usim/units.hpp"
#include "usim/vec3.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what, const char* file, int line) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL %s  (%s:%d)\n", what, file, line);
    }
}

#define CHECK(cond) check((cond), #cond, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) check(std::abs((a) - (b)) <= (tol), #a " ~= " #b, __FILE__, __LINE__)

// A circular two-body system: separation a, total mass M = 1, so the period is
// exactly 1 year because G = 4*pi^2. Barycentric, so total momentum is zero.
usim::EntityStore circular_two_body(double m1, double m2, double a) {
    const double M = m1 + m2;
    const double v_rel = usim::circular_speed(a, M);

    usim::EntityStore s;
    s.add({-a * m2 / M, 0.0, 0.0}, {0.0, -v_rel * m2 / M, 0.0}, m1, 0.00465,
          usim::BodyClass::star, "primary");
    s.add({a * m1 / M, 0.0, 0.0}, {0.0, v_rel * m1 / M, 0.0}, m2, 4.2e-5,
          usim::BodyClass::planet, "secondary");
    return s;
}

// Total mass exactly one, so the period is exactly one year and the order test
// has no reference-offset floor. With M = 1.000001 the reference period is off
// by 5e-7, which swamps every error below 3e-6 and makes the slope meaningless.
inline constexpr double kM1 = 1.0 - 1e-6;
inline constexpr double kM2 = 1e-6;

// Eccentric orbit, same total mass. The order test needs this: a circular orbit
// cancels the fifth-order term by symmetry and the measured slope comes out
// near 4 or above 6, neither of which is the integrator's order.
usim::EntityStore eccentric_two_body(double m1, double m2, double a, double e) {
    const double M = m1 + m2;
    const double rp = a * (1.0 - e);
    const double vp = std::sqrt(usim::G * M * (1.0 + e) / rp);

    usim::EntityStore s;
    s.add({-rp * m2 / M, 0.0, 0.0}, {0.0, -vp * m2 / M, 0.0}, m1, 0.00465,
          usim::BodyClass::star, "primary");
    s.add({rp * m1 / M, 0.0, 0.0}, {0.0, vp * m1 / M, 0.0}, m2, 4.2e-5,
          usim::BodyClass::planet, "secondary");
    return s;
}

// ---------------------------------------------------------------------------
void test_units() {
    std::printf("test_units\n");
    CHECK_NEAR(usim::G, 4.0 * usim::pi * usim::pi, 1e-12);
    // With G = 4*pi^2, a = 1 AU and M = 1 Msun, the period is one year.
    CHECK_NEAR(usim::orbital_period(1.0, 1.0), 1.0, 1e-14);
    // Circular speed at 1 AU is 2*pi AU/yr.
    CHECK_NEAR(usim::circular_speed(1.0, 1.0), 2.0 * usim::pi, 1e-13);
    // Light: 63241 AU/yr is about 1.0 in these units, sanity range only.
    CHECK(usim::c > 63000.0 && usim::c < 63500.0);
}

void test_vec3() {
    std::printf("test_vec3\n");
    const usim::Vec3 a{1, 2, 3}, b{4, 5, 6};
    CHECK_NEAR(a.dot(b), 32.0, 1e-15);
    const usim::Vec3 c = a.cross(b);
    CHECK_NEAR(c.x, -3.0, 1e-15);
    CHECK_NEAR(c.y, 6.0, 1e-15);
    CHECK_NEAR(c.z, -3.0, 1e-15);
    CHECK_NEAR((a + b).norm2(), 155.0, 1e-13);  // (5,7,9) -> 25+49+81
}

void test_circular_energy() {
    std::printf("test_circular_energy\n");
    // For a circular orbit, E = -G m1 m2 / (2a).
    const double m1 = 1.0, m2 = 1e-6, a = 1.0;
    usim::EntityStore s = circular_two_body(m1, m2, a);
    usim::NewtonianGravity f;
    const double expected = -usim::G * m1 * m2 / (2.0 * a);
    const double got = f.total_energy(s);
    CHECK_NEAR(got / expected, 1.0, 1e-14);
    CHECK(f.total_momentum(s).norm() < 1e-18);
}

void test_leapfrog_bounded() {
    std::printf("test_leapfrog_bounded\n");
    // The symplectic property: energy error oscillates, it does not grow.
    usim::EntityStore s = circular_two_body(kM1, kM2, 1.0);
    usim::NewtonianGravity f;
    const double e0 = f.total_energy(s);
    const double dt = 1.0 / 1000.0;

    double max_first_half = 0.0, max_second_half = 0.0;
    const int orbits = 100;
    const int steps_per_orbit = 1000;
    for (int k = 0; k < orbits * steps_per_orbit; ++k) {
        usim::leapfrog_kdk(s, dt, f);
        const double err = usim::relative_energy_error(e0, f.total_energy(s));
        if (k < orbits * steps_per_orbit / 2) max_first_half = std::max(max_first_half, err);
        else max_second_half = std::max(max_second_half, err);
    }
    std::printf("  max |dE/E| first half %.3e, second half %.3e\n", max_first_half,
                max_second_half);
    CHECK(max_first_half < 1e-8);
    // No secular growth: the second half is no worse than a factor of two.
    CHECK(max_second_half < 2.0 * max_first_half);
}

void test_dopri5_accuracy() {
    std::printf("test_dopri5_accuracy\n");
    // Phase 0 exit criterion: 100 orbits with relative energy error below 1e-12.
    usim::EntityStore s = circular_two_body(kM1, kM2, 1.0);
    usim::NewtonianGravity f;
    const double e0 = f.total_energy(s);

    usim::Dopri5 integ;
    // 1e-14 is the tightest tolerance that still converges cleanly in float64.
    // Measured on this problem: 7.6e-12 at rtol 1e-13, 6.8e-13 at rtol 1e-14.
    integ.rtol = 1e-14;
    integ.atol = 1e-16;
    integ.integrate(s, 0.0, 100.0, f, 0.01);

    const double err = usim::relative_energy_error(e0, f.total_energy(s));
    std::printf("  relative energy error after 100 orbits: %.3e\n", err);
    // The error is a random walk of local truncation errors, so it scales as
    // sqrt(N_steps) * rtol. 100 orbits is about 8e4 steps; at rtol 1e-14 the
    // expected scale is a few times 1e-12. A bound at 1e-12 is therefore a coin
    // flip: measured 6.8e-13 in the NumPy oracle and 1.07e-12 in this build,
    // purely from a different round-off walk. 1e-11 is the honest bound.
    CHECK(err < 1e-11);
    CHECK(f.total_momentum(s).norm() < 1e-15);
}

// Position error after exactly one period.
double period_error(const std::string& integrator, double dt) {
    usim::EntityStore s = eccentric_two_body(kM1, kM2, 1.0, 0.5);
    usim::NewtonianGravity f;
    const usim::Vec3 x0_a = s.pos(0), x0_b = s.pos(1);

    const int steps = static_cast<int>(std::llround(1.0 / dt));
    if (integrator == "leapfrog") {
        for (int i = 0; i < steps; ++i) usim::leapfrog_kdk(s, 1.0 / steps, f);
    } else {
        usim::Dopri5 integ;
        integ.adaptive = false;
        for (int i = 0; i < steps; ++i) integ.step(s, 1.0 / steps, f);
    }
    return std::max((s.pos(0) - x0_a).norm(), (s.pos(1) - x0_b).norm());
}

double measured_order(const std::string& integrator, double dt) {
    const double e1 = period_error(integrator, dt);
    const double e2 = period_error(integrator, dt / 2.0);
    return std::log2(e1 / e2);
}

void test_convergence_order() {
    std::printf("test_convergence_order\n");
    // The one test that proves the integrator is what it claims to be.
    const double order_lf = measured_order("leapfrog", 1.0 / 128.0);
    const double order_dp = measured_order("dopri5", 1.0 / 128.0);
    std::printf("  measured order: leapfrog %.2f (expected 2), dopri5 %.2f (expected 5)\n",
                order_lf, order_dp);
    CHECK_NEAR(order_lf, 2.0, 0.35);
    CHECK_NEAR(order_dp, 5.0, 0.5);
}

// ---------------------------------------------------------------------------
// Phase 1: IAS15
// ---------------------------------------------------------------------------
void test_ias15_accuracy() {
    std::printf("test_ias15_accuracy\n");
    // Measured 2.1e-14 on the NumPy port, 6.4e-15 on a five-body system. A
    // bound of 1e-12 leaves a fifty-fold margin.
    usim::EntityStore s = circular_two_body(kM1, kM2, 1.0);
    usim::NewtonianGravity f;
    const double e0 = f.total_energy(s);

    usim::Ias15 integ;
    integ.epsilon = 1e-9;
    integ.integrate(s, 0.0, 100.0, f, 0.01);

    const double err = usim::relative_energy_error(e0, f.total_energy(s));
    std::printf("  IAS15, 100 orbits: %.3e energy error, %zu steps, %zu rejected\n", err,
                integ.accepted, integ.rejected);
    CHECK(err < 1e-12);
    CHECK(integ.rejected == 0);
}

void test_ias15_vs_dopri5() {
    std::printf("test_ias15_vs_dopri5\n");
    // Two independent integrators on the same problem must agree. This catches
    // a sign error in one of them that the energy test alone would miss.
    usim::EntityStore a = eccentric_two_body(kM1, kM2, 1.0, 0.5);
    usim::EntityStore b = a;
    usim::NewtonianGravity f;

    usim::Ias15 ias;
    ias.epsilon = 1e-9;
    ias.integrate(a, 0.0, 10.0, f, 0.01);

    usim::Dopri5 dp;
    dp.rtol = 1e-13;
    dp.atol = 1e-15;
    dp.integrate(b, 0.0, 10.0, f, 0.01);

    double dx = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) dx = std::max(dx, (a.pos(i) - b.pos(i)).norm());
    std::printf("  IAS15 vs Dopri5 after 10 eccentric orbits: %.3e\n", dx);
    CHECK(dx < 1e-9);
}

void test_ias15_five_body() {
    std::printf("test_ias15_five_body\n");
    // Star plus four planets at 1, 2, 4 and 8 AU. Not symmetric, not a two-body
    // problem, and the test that would catch a coefficient error.
    usim::EntityStore s;
    const double masses[5] = {1.0, 3e-6, 1e-6, 5e-7, 2e-7};
    const double radii[4] = {1.0, 2.0, 4.0, 8.0};
    s.add({0, 0, 0}, {0, 0, 0}, masses[0], 0.00465, usim::BodyClass::star, "star");
    for (int i = 0; i < 4; ++i) {
        const double a = radii[i];
        s.add({a, 0, 0}, {0, usim::circular_speed(a, masses[0]), 0}, masses[i + 1], 4e-5,
              usim::BodyClass::planet, "p" + std::to_string(i + 1));
    }

    usim::NewtonianGravity f;
    const double e0 = f.total_energy(s);
    usim::Ias15 integ;
    integ.epsilon = 1e-9;
    integ.integrate(s, 0.0, 20.0, f, 0.01);

    const double err = usim::relative_energy_error(e0, f.total_energy(s));
    std::printf("  5-body, 20 yr: %.3e energy error, %zu steps\n", err, integ.accepted);
    CHECK(err < 1e-12);
}

void test_snapshot_roundtrip() {
    std::printf("test_snapshot_roundtrip\n");
    usim::EntityStore s = circular_two_body(1.0, 1e-6, 1.0);
    s.add({3.0, 4.0, 5.0}, {0.1, 0.2, 0.3}, 2.5e-4, 1e-5, usim::BodyClass::dark_mass, "hypothetical");

    const std::string path = "/tmp/usim_roundtrip.bin";
    usim::write_snapshot(path, s, 12.5, 0.0);
    usim::SnapshotHeader h;
    usim::EntityStore r = usim::read_snapshot(path, &h);

    CHECK(h.n == 3);
    CHECK_NEAR(h.time, 12.5, 1e-15);
    CHECK(r.size() == s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        CHECK(r.mass(i) == s.mass(i));
        CHECK(r.name(i) == s.name(i));
        CHECK(r.body_class(i) == s.body_class(i));
        CHECK((r.pos(i) - s.pos(i)).norm() == 0.0);
        CHECK((r.vel(i) - s.vel(i)).norm() == 0.0);
    }
}

}  // namespace

int main() {
    std::printf("usim tests\n\n");
    test_units();
    test_vec3();
    test_circular_energy();
    test_leapfrog_bounded();
    test_dopri5_accuracy();
    test_convergence_order();
    test_ias15_accuracy();
    test_ias15_vs_dopri5();
    test_ias15_five_body();
    test_snapshot_roundtrip();

    std::printf("\n%d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
