// usim - unit system and physical constants
//
// Rule 3 of the architecture: never SI. The working system is AU, year, solar
// mass. In those units the gravitational constant is exactly 4*pi^2, which
// keeps every number in a range float64 handles well.
#pragma once

#include <cmath>

namespace usim {

inline constexpr double pi = 3.141592653589793238462643383279502884;

// Gravitational constant in AU^3 / (Msun * yr^2). Exact by construction.
inline constexpr double G = 4.0 * pi * pi;

// Speed of light in AU / yr.
inline constexpr double c = 63241.07708426628;

// Derived conversions, for reporting only. Never used inside the integrator.
inline constexpr double au_in_m = 1.495978707e11;
inline constexpr double msun_in_kg = 1.98892e30;
inline constexpr double yr_in_s = 3.15576e7;
inline constexpr double day_in_yr = 1.0 / 365.25;
inline constexpr double rs_km_per_msun = 2.95325008;  // Schwarzschild radius

// Orbital period for a circular orbit of semi-major axis a about total mass M.
// With G = 4*pi^2 and a = 1, M = 1 this returns exactly 1 year, which is the
// units test in tests/test_main.cpp.
inline double orbital_period(double a, double M) {
    return 2.0 * pi * std::sqrt(a * a * a / (G * M));
}

// Circular orbital speed at separation r for total mass M.
inline double circular_speed(double r, double M) {
    return std::sqrt(G * M / r);
}

}  // namespace usim
