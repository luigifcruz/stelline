#pragma once

#include <cmath>
#include <string>

#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <jetstream/domains/core/ones_tensor/block.hh>
#include <jetstream/flowgraph_view.hh>
#include <jetstream/memory/axis.hh>

#include "helpers.hh"
#include "../src/fs/metadata.hh"

namespace Jetstream::Testing {

enum class Scan { Sidereal, Fixed, Passive };

struct PhaseCenterScan {
    Scan scan;
    std::string name;
    F64 longitude;
    F64 latitude;

    bool drift() const { return scan != Scan::Sidereal; }
    std::string mode() const { return drift() ? "driftscan" : "sidereal"; }
};

inline const PhaseCenterScan kScans[] = {
    {Scan::Sidereal, "radec-test", 1.25, -0.32},
    {Scan::Fixed, "parked-beam", 0.0, 0.45},
    {Scan::Passive, "Stay put", 1.6, 0.65},
};

// Both writers receive the same three good timestamps and a fourth that
// must fail. Use bounded environment intervals so a lookup at t=0 is detectable.
template<class Writer, class Setup>
void RecordScan(const std::filesystem::path& path, const PhaseCenterScan& target, bool jitter,
                const Shape& shape, const std::string& dtype, Setup setup) {
    constexpr U64 span = 16000;
    Flowgraph graph;
    REQUIRE(graph.create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    setup(graph);
    auto& env = graph.environment();
    const std::string command = "observation.phase_center.";
    const std::string dish = "observatory.antenna.1a.pointing.";
    SetEnvironment(graph, command + "mode", target.mode());
    SetEnvironment(graph, command + "source_name", target.name);
    const auto lon = command + (target.drift() ? "az" : "ra");
    const auto lat = command + (target.drift() ? "el" : "dec");
    if (target.scan != Scan::Passive) {
        SetEnvironment(graph, lon, target.longitude);
        SetEnvironment(graph, lat, target.latitude);
        REQUIRE(env.set(lon, RealValue{target.longitude + 2 * M_PI + 5e-13}, span, 2 * span) == Result::SUCCESS);
    }

    const auto readbacks = [&](U64 block) {
        const F64 offset = jitter ? (block == 1 ? -0.00008 : 0.00012) : 0.0;
        const F64 parkedOffset = block == 0 ? 0.0 : offset;
        for (const auto& prefix : {dish, dish + "actual_"}) {
            SetEnvironment(graph, prefix + "ra", target.longitude + offset);
            SetEnvironment(graph, prefix + "dec", target.latitude - offset);
            SetEnvironment(graph, prefix + "source_name", jitter ? "dish-" + std::to_string(block) : target.name);
        }
        SetEnvironment(graph, dish + "az", 2.0 + offset);
        SetEnvironment(graph, dish + "el", 0.9 - offset);
        const bool passive = target.scan == Scan::Passive;
        SetEnvironment(graph, dish + "actual_az", (passive ? target.longitude : 1.6) + parkedOffset);
        SetEnvironment(graph, dish + "actual_el", (passive ? target.latitude : 0.65) - parkedOffset);
    };
    readbacks(0);

    Blocks::OnesTensor config;
    config.shape = shape;
    config.dataType = dtype;
    REQUIRE(graph.blockCreate("source", config, {}, DeviceType::CUDA) == Result::SUCCESS);
    Flowgraph::View::BlockData source;
    REQUIRE(graph.view().block("source", source) == Result::SUCCESS);
    auto input = source.outputs.at("buffer").tensor;
    REQUIRE(SetSignalAxes(input, {.sample = Index{0}, .batch = {}, .channel = Index{2}}) == Result::SUCCESS);
    REQUIRE(input.setAttribute("timestamp", U64{0}) == Result::SUCCESS);
    REQUIRE(input.setAttribute("duration", span) == Result::SUCCESS);
    TensorMap inputs;
    inputs["input"].requested("source", "buffer");
    Writer writer;
    writer.filepath = path.string();
    writer.recording = true;
    REQUIRE(graph.blockCreate("writer", writer, inputs, DeviceType::CUDA) == Result::SUCCESS);
    for (U64 block = 0; block < 4; ++block) {
        CAPTURE(block);
        readbacks(block);
        // A rejected block after a gap must not append padding either.
        const U64 timestamp = (block == 3 && !jitter ? 5 : block) * span;
        if (block == 3) {
            if (jitter && target.scan == Scan::Fixed) {
                SetEnvironment(graph, command + "mode", "sidereal");
                SetEnvironment(graph, command + "ra", target.longitude);
                SetEnvironment(graph, command + "dec", target.latitude);
            } else if (jitter && target.scan == Scan::Passive) {
                SetEnvironment(graph, command + "source_name", "new target");
            } else if (jitter) {
                for (const auto* field : {"mode", "source_name", "ra", "dec", "az", "el"}) {
                    REQUIRE(env.clear(command + field) == Result::SUCCESS);
                }
            } else if (target.scan == Scan::Passive) {
                SetEnvironment(graph, lon, target.longitude);
                SetEnvironment(graph, lat, target.latitude);
            } else if (target.scan == Scan::Fixed) {
                // Only the second missing block has a different command. The input is valid again.
                REQUIRE(env.set(lon, RealValue{target.longitude + 1.1e-12}, 4 * span, 4 * span) == Result::SUCCESS);
            } else {
                REQUIRE(env.set(lon, RealValue{target.longitude + 1.1e-12}, timestamp) == Result::SUCCESS);
            }
        }
        REQUIRE(input.setAttribute("timestamp", timestamp) == Result::SUCCESS);
        REQUIRE(graph.compute() == Result::SUCCESS);
        Flowgraph::View::BlockData state;
        REQUIRE(graph.view().block("writer", state) == Result::SUCCESS);
        INFO(state.diagnostic);
        REQUIRE(state.state == (block == 3 ? Block::State::Errored : Block::State::Created));
        if (block == 3) {
            CHECK(state.diagnostic.find("Phase center") != std::string::npos);
        }
    }
    REQUIRE(graph.blockDestroy("writer", false) == Result::SUCCESS);
    REQUIRE(graph.blockDestroy("source", false) == Result::SUCCESS);
    REQUIRE(graph.destroy() == Result::SUCCESS);
}

template<class Reader>
void CheckScanPlayback(const std::filesystem::path& path, const PhaseCenterScan& target) {
    Flowgraph graph;
    REQUIRE(graph.create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    auto& env = graph.environment();
    const std::string prefix = "observation.phase_center.";
    for (const auto* field : {"ra", "dec", "az", "el"}) {
        SetEnvironment(graph, prefix + field, 99.0);
    }
    Reader reader;
    reader.filepath = path.string();
    reader.batchSize = 1;
    reader.playing = true;
    REQUIRE(graph.blockCreate("reader", reader, {}, DeviceType::CPU) == Result::SUCCESS);
    REQUIRE(graph.compute() == Result::SUCCESS);
    TextValue text;
    REQUIRE(env.tryGet(prefix + "source_name", text));
    CHECK(text.value == target.name);
    REQUIRE(env.tryGet(prefix + "mode", text));
    CHECK(text.value == target.mode());
    RealValue angle;
    REQUIRE(env.tryGet(prefix + (target.drift() ? "az" : "ra"), angle));
    CHECK_THAT(angle.value, Catch::Matchers::WithinAbs(target.longitude, 1e-14));
    REQUIRE(env.tryGet(prefix + (target.drift() ? "el" : "dec"), angle));
    CHECK_THAT(angle.value, Catch::Matchers::WithinAbs(target.latitude, 1e-14));
    CHECK_FALSE(env.has(prefix + (target.drift() ? "ra" : "az")));
    CHECK_FALSE(env.has(prefix + (target.drift() ? "dec" : "el")));

    Modules::TelescopeInfo telescope;
    REQUIRE(env.tryGet("observatory", telescope));
    REQUIRE_FALSE(telescope.antennas.empty());
    for (const auto& antenna : telescope.antennas) {
        const auto& p = antenna.pointing;
        CHECK(p.source_name == target.name);
        CHECK(p.mode == target.mode());
        REQUIRE(p.az.has_value() == target.drift());
        REQUIRE(p.el.has_value() == target.drift());
        REQUIRE(p.ra.has_value() != target.drift());
        REQUIRE(p.dec.has_value() != target.drift());
        CHECK_THAT(target.drift() ? *p.az : *p.ra, Catch::Matchers::WithinAbs(target.longitude, 1e-14));
        CHECK_THAT(target.drift() ? *p.el : *p.dec, Catch::Matchers::WithinAbs(target.latitude, 1e-14));
    }
    REQUIRE(graph.blockDestroy("reader", false) == Result::SUCCESS);
    REQUIRE(graph.destroy() == Result::SUCCESS);
}

}  // namespace Jetstream::Testing
