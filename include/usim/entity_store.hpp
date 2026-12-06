// usim - the entity store (layer L1)
//
// Structure-of-arrays, not array-of-structs: positions live in one contiguous
// block of 3N doubles. That is what makes the GPU kernel coalesce and what
// lets the compiler vectorise the force loop. Retrofitting this later is a
// rewrite, so it is the first thing built.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "usim/vec3.hpp"

namespace usim {

// The body classes the simulator understands. "Undiscovered" bodies are not a
// special case: they are records whose parameters are unknown, carrying the
// same physics as a planet or a black hole.
enum class BodyClass {
    star,
    planet,
    moon,
    black_hole,
    dark_mass,      // mass, no light: subhalo, primordial black hole
    test_particle,  // massless tracer, feels but does not pull
    custom,
};

inline const char* to_string(BodyClass c) {
    switch (c) {
        case BodyClass::star: return "star";
        case BodyClass::planet: return "planet";
        case BodyClass::moon: return "moon";
        case BodyClass::black_hole: return "black_hole";
        case BodyClass::dark_mass: return "dark_mass";
        case BodyClass::test_particle: return "test_particle";
        case BodyClass::custom: return "custom";
    }
    return "custom";
}

inline BodyClass body_class_from_string(const std::string& s) {
    if (s == "star") return BodyClass::star;
    if (s == "planet") return BodyClass::planet;
    if (s == "moon") return BodyClass::moon;
    if (s == "black_hole") return BodyClass::black_hole;
    if (s == "dark_mass") return BodyClass::dark_mass;
    if (s == "test_particle") return BodyClass::test_particle;
    return BodyClass::custom;
}

class EntityStore {
public:
    std::size_t size() const { return mass_.size(); }

    // --- construction -----------------------------------------------------
    std::size_t add(Vec3 pos, Vec3 vel, double mass, double radius, BodyClass cls,
                    const std::string& name) {
        x_.insert(x_.end(), {pos.x, pos.y, pos.z});
        v_.insert(v_.end(), {vel.x, vel.y, vel.z});
        mass_.push_back(mass);
        radius_.push_back(radius);
        cls_.push_back(cls);
        name_.push_back(name);
        return mass_.size() - 1;
    }

    // --- access -----------------------------------------------------------
    Vec3 pos(std::size_t i) const { return {x_[3 * i], x_[3 * i + 1], x_[3 * i + 2]}; }
    Vec3 vel(std::size_t i) const { return {v_[3 * i], v_[3 * i + 1], v_[3 * i + 2]}; }
    void set_pos(std::size_t i, Vec3 p) { x_[3 * i] = p.x; x_[3 * i + 1] = p.y; x_[3 * i + 2] = p.z; }
    void set_vel(std::size_t i, Vec3 w) { v_[3 * i] = w.x; v_[3 * i + 1] = w.y; v_[3 * i + 2] = w.z; }

    double mass(std::size_t i) const { return mass_[i]; }
    double radius(std::size_t i) const { return radius_[i]; }
    BodyClass body_class(std::size_t i) const { return cls_[i]; }
    const std::string& name(std::size_t i) const { return name_[i]; }

    // Raw SoA views, for the kernel and for I/O.
    const std::vector<double>& positions_flat() const { return x_; }
    const std::vector<double>& velocities_flat() const { return v_; }
    std::vector<double>& positions_flat() { return x_; }
    std::vector<double>& velocities_flat() { return v_; }
    const std::vector<double>& masses() const { return mass_; }

    double total_mass() const {
        double m = 0.0;
        for (double v : mass_) m += v;
        return m;
    }

    Vec3 centre_of_mass() const {
        Vec3 r;
        double m = 0.0;
        for (std::size_t i = 0; i < size(); ++i) {
            r += pos(i) * mass_[i];
            m += mass_[i];
        }
        return m > 0.0 ? r / m : r;
    }

private:
    std::vector<double> x_;       // 3N
    std::vector<double> v_;       // 3N
    std::vector<double> mass_;    // N
    std::vector<double> radius_;  // N, physical radius in AU
    std::vector<BodyClass> cls_;  // N
    std::vector<std::string> name_;
};

}  // namespace usim
