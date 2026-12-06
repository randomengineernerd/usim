// usim_sim - the command-line driver (layer L4)
//
// Reads a scene, integrates, writes snapshots, reports conservation.
// Scene formats live in include/usim/scene.hpp: .json for the entity layer
// (body classes, uncertainties, provenance), .cfg for a zero-dependency run.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "usim/entity_store.hpp"
#include "usim/scene.hpp"
#include "usim/forces.hpp"
#include "usim/ias15.hpp"
#include "usim/integrators.hpp"
#include "usim/snapshot.hpp"
#include "usim/units.hpp"

namespace {

constexpr const char* kVersion = "usim 0.3.1 (phase 2)";

usim::EntityStore build_store(const usim::SceneSpec& spec) {
    usim::EntityStore s;
    for (const auto& b : spec.bodies)
        s.add(b.pos, b.vel, b.mass, b.radius, usim::body_class_from_string(b.cls), b.name);
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/two_body.cfg";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--version") { std::cout << kVersion << "\n"; return 0; }
        if (arg == "--help" || arg == "-h") {
            std::cout << kVersion << "\n\n"
                      << "usage: usim_sim [--config FILE] [--integrator NAME] [--dt VALUE]\n"
                      << "                [--out PREFIX] [--version]\n";
            return 0;
        }
        if (arg == "--config" && i + 1 < argc) config_path = argv[++i];
    }

    usim::SceneSpec spec;
    try {
        spec = usim::load_scene(config_path);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    // Command line overrides the config file.
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--integrator" && i + 1 < argc) spec.integrator = argv[++i];
        else if (arg == "--dt" && i + 1 < argc) spec.dt = std::stod(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) spec.out = argv[++i];
    }

    if (spec.bodies.empty()) {
        std::cerr << "error: no bodies in " << config_path << "\n";
        return 1;
    }

    // Create the output directory: a first run must not fail because out/ is
    // missing.
    const std::filesystem::path out_path(spec.out);
    if (out_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }

    usim::EntityStore store = build_store(spec);
    usim::NewtonianGravity force;
    force.softening = spec.softening;

    const double e0 = force.total_energy(store);
    const usim::Vec3 p0 = force.total_momentum(store);

    std::cout << kVersion << "\n"
              << "config      " << config_path << "\n"
              << "bodies      " << store.size() << "\n"
              << "integrator  " << spec.integrator << "  dt " << spec.dt << "\n"
              << "tmax        " << spec.tmax << " yr\n"
              << "energy0     " << std::setprecision(17) << e0 << "\n";

    const auto t_start = std::chrono::steady_clock::now();
    double max_energy_err = 0.0;
    usim::Dopri5 dopri;
    dopri.rtol = 1e-13;
    dopri.atol = 1e-15;
    usim::Ias15 ias15;
    ias15.epsilon = 1e-9;

    double t = 0.0;
    int index = 0;
    auto write = [&](double time) {
        std::ostringstream name;
        name << spec.out << "_" << std::setw(5) << std::setfill('0') << index++ << ".bin";
        try {
            usim::write_snapshot(name.str(), store, time, force.softening);
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            std::exit(1);
        }
    };

    write(0.0);

    while (t < spec.tmax - 1e-12) {
        const double next = std::min(t + spec.snapshot_every, spec.tmax);

        if (spec.integrator == "leapfrog") {
            double tt = t;
            while (tt < next - 1e-12) {
                const double h = std::min(spec.dt, next - tt);
                usim::leapfrog_kdk(store, h, force);
                tt += h;
            }
        } else if (spec.integrator == "dopri5") {
            dopri.integrate(store, t, next, force, spec.dt);
        } else if (spec.integrator == "ias15") {
            ias15.integrate(store, t, next, force, spec.dt);
        } else {
            std::cerr << "error: unknown integrator '" << spec.integrator
                      << "' (use leapfrog, dopri5 or ias15)\n";
            return 1;
        }

        t = next;
        const double err = usim::relative_energy_error(e0, force.total_energy(store));
        max_energy_err = std::max(max_energy_err, err);
        write(t);
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double wall = std::chrono::duration<double>(t_end - t_start).count();
    const usim::Vec3 p1 = force.total_momentum(store);

    std::cout << "snapshots   " << index << "\n"
              << "energy      " << std::setprecision(17) << force.total_energy(store) << "\n"
              << "max |dE/E|  " << std::scientific << max_energy_err << "\n"
              << "|dP|        " << (p1 - p0).norm() << "\n";
    if (spec.integrator == "dopri5")
        std::cout << "steps       " << dopri.accepted << " accepted, "
                  << dopri.rejected << " rejected\n";
    if (spec.integrator == "ias15")
        std::cout << "steps       " << ias15.accepted << " accepted, "
                  << ias15.rejected << " rejected\n";
    std::cout << "wall        " << std::fixed << std::setprecision(3) << wall << " s\n";
    return 0;
}
