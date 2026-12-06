// usim - snapshot I/O (layer L1, the reproducibility record)
//
// A self-describing binary format: the units, G and softening are written into
// every file, so a snapshot read by an analysis script two years from now
// still means the same thing. HDF5 replaces this in Phase 2; the interface
// stays, the encoding changes.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "usim/entity_store.hpp"
#include "usim/units.hpp"

namespace usim {

inline constexpr char kSnapshotMagic[8] = {'U', 'S', 'I', 'M', 'S', 'N', 'P', '1'};
inline constexpr std::int32_t kSnapshotVersion = 1;

struct SnapshotHeader {
    std::int32_t version = kSnapshotVersion;
    std::int32_t n = 0;
    double time = 0.0;
    double g = G;
    double softening = 0.0;
    double length_unit_au = 1.0;
    double mass_unit_msun = 1.0;
    double time_unit_yr = 1.0;
};

inline void write_snapshot(const std::string& path, const EntityStore& s, double time,
                           double softening) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open snapshot for writing: " + path);

    out.write(kSnapshotMagic, 8);
    SnapshotHeader h;
    h.n = static_cast<std::int32_t>(s.size());
    h.time = time;
    h.softening = softening;
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));

    for (std::size_t i = 0; i < s.size(); ++i) {
        const double m = s.mass(i);
        const double r = s.radius(i);
        const std::int32_t cls = static_cast<std::int32_t>(s.body_class(i));
        out.write(reinterpret_cast<const char*>(&m), sizeof(m));
        out.write(reinterpret_cast<const char*>(&r), sizeof(r));
        out.write(reinterpret_cast<const char*>(&cls), sizeof(cls));
    }

    const auto& x = s.positions_flat();
    const auto& v = s.velocities_flat();
    out.write(reinterpret_cast<const char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(double)));
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));

    // Length-prefixed names, so the round trip is lossless.
    for (std::size_t i = 0; i < s.size(); ++i) {
        const std::string& nm = s.name(i);
        const std::uint32_t len = static_cast<std::uint32_t>(nm.size());
        out.write(reinterpret_cast<const char*>(&len), sizeof(len));
        out.write(nm.data(), len);
    }
}

inline EntityStore read_snapshot(const std::string& path, SnapshotHeader* header = nullptr) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open snapshot: " + path);

    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, kSnapshotMagic, 8) != 0)
        throw std::runtime_error("not a usim snapshot: " + path);

    SnapshotHeader h;
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (h.version != kSnapshotVersion)
        throw std::runtime_error("unsupported snapshot version");
    if (header) *header = h;

    const std::size_t n = static_cast<std::size_t>(h.n);
    std::vector<double> mass(n), radius(n);
    std::vector<std::int32_t> cls(n);
    for (std::size_t i = 0; i < n; ++i) {
        in.read(reinterpret_cast<char*>(&mass[i]), sizeof(double));
        in.read(reinterpret_cast<char*>(&radius[i]), sizeof(double));
        in.read(reinterpret_cast<char*>(&cls[i]), sizeof(std::int32_t));
    }

    std::vector<double> x(3 * n), v(3 * n);
    in.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(double)));
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));

    EntityStore s;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t len = 0;
        in.read(reinterpret_cast<char*>(&len), sizeof(len));
        std::string nm(len, '\0');
        if (len) in.read(nm.data(), len);
        s.add({x[3 * i], x[3 * i + 1], x[3 * i + 2]}, {v[3 * i], v[3 * i + 1], v[3 * i + 2]},
              mass[i], radius[i], static_cast<BodyClass>(cls[i]), nm);
    }
    return s;
}

// Human-readable dump, for eyeballing a run without any tooling.
inline void write_snapshot_csv(const std::string& path, const EntityStore& s, double time) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot open csv for writing: " + path);
    out << "time,name,class,mass,radius,x,y,z,vx,vy,vz\n";
    for (std::size_t i = 0; i < s.size(); ++i) {
        const Vec3 p = s.pos(i), w = s.vel(i);
        out << time << ',' << s.name(i) << ',' << to_string(s.body_class(i)) << ','
            << s.mass(i) << ',' << s.radius(i) << ',' << p.x << ',' << p.y << ',' << p.z << ','
            << w.x << ',' << w.y << ',' << w.z << '\n';
    }
}

}  // namespace usim
