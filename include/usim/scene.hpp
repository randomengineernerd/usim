// usim - scene files (layer L1)
//
// Two formats, one struct:
//   .cfg   the legacy key=value format, no dependencies
//   .json  the entity format: body classes, uncertainties, provenance
//
// The JSON path needs nlohmann/json. Without it the build still works and JSON
// files are rejected with a message telling you what to install.
#pragma once

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "usim/entity_store.hpp"
#include "usim/vec3.hpp"

#if defined(USIM_HAVE_NLOHMANN_JSON)
#include <nlohmann/json.hpp>
#elif defined(__has_include)
#if __has_include(<nlohmann/json.hpp>)
#include <nlohmann/json.hpp>
#define USIM_HAVE_NLOHMANN_JSON 1
#endif
#endif

namespace usim {

struct BodySpec {
    std::string name = "body";
    std::string cls = "custom";
    double mass = 0.0;
    double radius = 0.0;
    Vec3 pos{};
    Vec3 vel{};
};

struct SceneSpec {
    std::string name;
    double tmax = 1.0;
    double snapshot_every = 0.25;
    double softening = 0.0;
    double dt = 0.01;
    std::string integrator = "ias15";
    std::string out = "out/snapshot";
    std::vector<BodySpec> bodies;
};

namespace detail {

inline std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

inline Vec3 parse_vec3(const std::string& text) {
    Vec3 v;
    std::stringstream ss(text);
    std::string item;
    double comp[3] = {0.0, 0.0, 0.0};
    int i = 0;
    while (std::getline(ss, item, ',') && i < 3) comp[i++] = std::stod(trim(item));
    v.x = comp[0];
    v.y = comp[1];
    v.z = comp[2];
    return v;
}

}  // namespace detail

// --- legacy key=value format ------------------------------------------------
inline SceneSpec load_scene_cfg(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open config: " + path);

    SceneSpec spec;
    BodySpec current;
    bool in_body = false;

    auto flush_body = [&]() {
        if (in_body) spec.bodies.push_back(current);
        current = BodySpec{};
        in_body = false;
    };

    std::string line;
    while (std::getline(in, line)) {
        const auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = detail::trim(line);
        if (line.empty()) continue;

        if (line.front() == '[' && line.back() == ']') {
            const std::string section = detail::trim(line.substr(1, line.size() - 2));
            flush_body();
            in_body = (section == "body");
            continue;
        }

        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = detail::trim(line.substr(0, eq));
        const std::string val = detail::trim(line.substr(eq + 1));

        if (in_body) {
            if (key == "name") current.name = val;
            else if (key == "class") current.cls = val;
            else if (key == "mass") current.mass = std::stod(val);
            else if (key == "radius") current.radius = std::stod(val);
            else if (key == "pos") current.pos = detail::parse_vec3(val);
            else if (key == "vel") current.vel = detail::parse_vec3(val);
        } else {
            if (key == "tmax") spec.tmax = std::stod(val);
            else if (key == "snapshot_every") spec.snapshot_every = std::stod(val);
            else if (key == "softening") spec.softening = std::stod(val);
            else if (key == "dt") spec.dt = std::stod(val);
            else if (key == "integrator") spec.integrator = val;
            else if (key == "out") spec.out = val;
        }
    }
    flush_body();
    return spec;
}

// --- entity format ----------------------------------------------------------
inline SceneSpec load_scene_json(const std::string& path) {
#if defined(USIM_HAVE_NLOHMANN_JSON)
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open config: " + path);

    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("invalid JSON in ") + path + ": " + e.what());
    }

    SceneSpec spec;
    spec.name = j.value("name", std::string("scene"));

    if (j.contains("run")) {
        const auto& run = j.at("run");
        spec.tmax = run.value("tmax", spec.tmax);
        spec.snapshot_every = run.value("snapshot_every", spec.snapshot_every);
        spec.softening = run.value("softening", spec.softening);
        spec.dt = run.value("dt", spec.dt);
        spec.integrator = run.value("integrator", spec.integrator);
        spec.out = run.value("out", spec.out);
    }

    if (!j.contains("bodies") || !j.at("bodies").is_array() || j.at("bodies").empty())
        throw std::runtime_error(path + ": bodies must be a non-empty array");

    for (const auto& item : j.at("bodies")) {
        BodySpec b;
        b.name = item.at("name").get<std::string>();
        b.cls = item.at("class").get<std::string>();
        b.mass = item.at("mass").get<double>();
        b.radius = item.value("radius", 0.0);

        const auto& p = item.at("position");
        const auto& v = item.at("velocity");
        if (p.size() != 3 || v.size() != 3)
            throw std::runtime_error(path + ": position and velocity must have three components");
        b.pos = {p[0].get<double>(), p[1].get<double>(), p[2].get<double>()};
        b.vel = {v[0].get<double>(), v[1].get<double>(), v[2].get<double>()};
        spec.bodies.push_back(b);
    }
    return spec;
#else
    (void)path;
    throw std::runtime_error(
        "JSON scenes need nlohmann/json. Install it with:  sudo apt install nlohmann-json3-dev"
        "  (or use a .cfg file)");
#endif
}

// Dispatch on the file extension.
inline SceneSpec load_scene(const std::string& path) {
    const auto dot = path.find_last_of('.');
    const std::string ext = (dot == std::string::npos) ? "" : path.substr(dot + 1);
    if (ext == "json") return load_scene_json(path);
    return load_scene_cfg(path);
}

}  // namespace usim
