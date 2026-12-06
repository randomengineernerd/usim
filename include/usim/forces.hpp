// usim - force models (layer L2)
//
// Phase 0 ships one model: point-mass Newtonian gravity with optional Plummer
// softening. The post-Newtonian terms of Phase 4 are added here as additional
// structs with the same interface, so the integrators never change.
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "usim/entity_store.hpp"
#include "usim/sum.hpp"
#include "usim/units.hpp"
#include "usim/vec3.hpp"

namespace usim {

struct NewtonianGravity {
    // Plummer softening length in AU. Zero means true point masses, which is
    // what the two-body validation test requires.
    double softening = 0.0;

    // Fill acc with the acceleration of every body, in AU/yr^2.
    void accelerations(const EntityStore& s, std::vector<double>& acc) const {
        const std::size_t n = s.size();
        acc.assign(3 * n, 0.0);
        if (n < 2) return;

        const double eps2 = softening * softening;
        const auto& x = s.positions_flat();
        const auto& m = s.masses();

        // Compensated accumulation per body per component. With N terms of
        // unequal size, naive summation stalls the conservation test at 1e-9.
        std::vector<CompensatedSum> ax(n), ay(n), az(n);

        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const double dx = x[3 * j] - x[3 * i];
                const double dy = x[3 * j + 1] - x[3 * i + 1];
                const double dz = x[3 * j + 2] - x[3 * i + 2];
                const double r2 = dx * dx + dy * dy + dz * dz + eps2;
                if (r2 <= 0.0) continue;

                const double inv_r = 1.0 / std::sqrt(r2);
                const double inv_r3 = inv_r * inv_r * inv_r;

                // Body j pulls i; body i pulls j, with opposite sign. The
                // symmetry halves the work and keeps momentum exact.
                const double fi = G * m[j] * inv_r3;
                const double fj = G * m[i] * inv_r3;

                ax[i].add(fi * dx); ay[i].add(fi * dy); az[i].add(fi * dz);
                ax[j].add(-fj * dx); ay[j].add(-fj * dy); az[j].add(-fj * dz);
            }
        }

        for (std::size_t i = 0; i < n; ++i) {
            acc[3 * i] = ax[i].value();
            acc[3 * i + 1] = ay[i].value();
            acc[3 * i + 2] = az[i].value();
        }
    }

    double kinetic_energy(const EntityStore& s) const {
        CompensatedSum e;
        for (std::size_t i = 0; i < s.size(); ++i)
            e.add(0.5 * s.mass(i) * s.vel(i).norm2());
        return e.value();
    }

    double potential_energy(const EntityStore& s) const {
        const double eps2 = softening * softening;
        CompensatedSum e;
        for (std::size_t i = 0; i < s.size(); ++i)
            for (std::size_t j = i + 1; j < s.size(); ++j) {
                const double r = (s.pos(j) - s.pos(i)).norm2() + eps2;
                if (r > 0.0) e.add(-G * s.mass(i) * s.mass(j) / std::sqrt(r));
            }
        return e.value();
    }

    double total_energy(const EntityStore& s) const {
        return kinetic_energy(s) + potential_energy(s);
    }

    Vec3 total_momentum(const EntityStore& s) const {
        Vec3 p;
        for (std::size_t i = 0; i < s.size(); ++i) p += s.vel(i) * s.mass(i);
        return p;
    }
};

// Relative energy drift, the number the conservation test reports.
inline double relative_energy_error(double e0, double e1) {
    const double scale = std::abs(e0) > 0.0 ? std::abs(e0) : 1.0;
    return std::abs(e1 - e0) / scale;
}

}  // namespace usim
