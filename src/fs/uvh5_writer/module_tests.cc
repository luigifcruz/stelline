#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <limits>
#include <memory>
#include <numbers>
#include <utility>

#include <jetstream/memory/axis.hh>
#include <jetstream/module_interface.hh>
#include <jetstream/registry.hh>

#include <stelline/uvh5_writer/module.hh>

#include "module_impl.hh"
#include "helpers.hh"

using namespace Jetstream;
using namespace Jetstream::Testing;

namespace {

std::shared_ptr<Module> BuildModule() {
    const auto implementations = Registry::ListAvailableModules("stelline_uvh5_writer");
    REQUIRE(implementations.size() == 1);

    const auto& implementation = implementations.front();
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("stelline_uvh5_writer",
                                  implementation.device,
                                  implementation.runtime,
                                  implementation.provider,
                                  module) == Result::SUCCESS);
    return module;
}

TensorMap InputMap(Tensor tensor) {
    TensorMap inputs;
    inputs["input"].requested("test", "input");
    inputs["input"].tensor = std::move(tensor);
    return inputs;
}

Tensor WriterInput(const DataType dtype) {
    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, dtype, {1, 3, 4, 4}) ==
            Result::SUCCESS);
    REQUIRE(SetSignalAxes(input, {
        .sample = Index{0},
        .channel = Index{2},
    }) == Result::SUCCESS);
    return input;
}

}  // namespace

TEST_CASE("Recording phase centers require a complete command and pin its namespace",
          "[stelline][uvh5_writer][fbh5_writer][module][phase_center]") {
    Flowgraph graph;
    REQUIRE(graph.create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    auto& env = graph.environment();
    const std::string dish = "observatory.antenna.1a.pointing.";
    const std::string command = "observation.phase_center.";
    SetEnvironment(graph, dish + "source_name", "target");
    SetEnvironment(graph, dish + "ra", 1.0);
    SetEnvironment(graph, dish + "dec", 0.1);
    SetEnvironment(graph, dish + "az", 2.0);
    SetEnvironment(graph, dish + "el", 0.2);

    Modules::RecordingPhaseCenter center;
    const auto resolve = [&] { return Modules::ResolvePhaseCenter(env, "[TEST]", "1a", 0, center); };
    const auto check = [&] { return Modules::CheckPhaseCenter(env, "[TEST]", "1a", 16, center); };

    SECTION("no commanded field permits a legacy substitution") {
        for (const auto* field : {"ra", "dec", "az", "el"}) {
            CAPTURE(field);
            SetEnvironment(graph, command + field, 0.1);
            CHECK(resolve() == Result::INCOMPLETE);
            REQUIRE(env.clear(command + field) == Result::SUCCESS);
        }
        SetEnvironment(graph, command + "mode", "sidereal");
        CHECK(resolve() == Result::INCOMPLETE);
        SetEnvironment(graph, command + "source_name", "target");
        SetEnvironment(graph, command + "ra", 1.0);
        CHECK(resolve() == Result::INCOMPLETE);
        SetEnvironment(graph, command + "dec", std::numeric_limits<F64>::quiet_NaN());
        CHECK(resolve() == Result::ERROR);
        SetEnvironment(graph, command + "mode", "unknown");
        SetEnvironment(graph, command + "dec", 0.1);
        CHECK(resolve() == Result::ERROR);
        SetEnvironment(graph, command + "mode", "driftscan");
        SetEnvironment(graph, command + "az", 0.9);
        CHECK(resolve() == Result::INCOMPLETE);
        SetEnvironment(graph, command + "el", std::numeric_limits<F64>::infinity());
        CHECK(resolve() == Result::ERROR);
        REQUIRE(env.clear(command + "az") == Result::SUCCESS);
        CHECK(resolve() == Result::INCOMPLETE);
    }

    SECTION("legacy readbacks are frozen and cannot become a command") {
        REQUIRE(resolve() == Result::SUCCESS);
        CHECK(center.legacy());
        SetEnvironment(graph, dish + "ra", 1.001);
        SetEnvironment(graph, dish + "dec", 0.1001);
        CHECK(check() == Result::SUCCESS);
        CHECK(center.longitude == 1.0);
        CHECK(center.latitude == 0.1);
        SetEnvironment(graph, dish + "source_name", "new");
        CHECK(check() == Result::ERROR);
        SetEnvironment(graph, dish + "source_name", "target");
        SetEnvironment(graph, command + "source_name", "target");
        SetEnvironment(graph, command + "ra", 1.0);
        SetEnvironment(graph, command + "dec", 0.1);
        CHECK(check() == Result::ERROR);
    }

    SECTION("an expired command cannot fall back even to identical legacy coordinates") {
        REQUIRE(env.set(command + "source_name", TextValue{"target"}, 0, 15) == Result::SUCCESS);
        REQUIRE(env.set(command + "ra", RealValue{1.0}, 0, 15) == Result::SUCCESS);
        REQUIRE(env.set(command + "dec", RealValue{0.1}, 0, 15) == Result::SUCCESS);
        REQUIRE(resolve() == Result::SUCCESS);
        CHECK_FALSE(center.legacy());
        CHECK_FALSE(center.driftScan());
        CHECK(check() == Result::ERROR);
    }

    SECTION("an empty mode infers the frame from the commanded source name") {
        SetEnvironment(graph, command + "mode", "");
        SetEnvironment(graph, command + "source_name", "target");
        SetEnvironment(graph, command + "ra", 1.5);
        SetEnvironment(graph, command + "dec", -0.2);
        REQUIRE(resolve() == Result::SUCCESS);
        CHECK(center.kind == Modules::RecordingPhaseCenter::Kind::Sidereal);
        SetEnvironment(graph, command + "source_name", "AzEl");
        SetEnvironment(graph, command + "az", 1.6);
        SetEnvironment(graph, command + "el", 0.3);
        REQUIRE(resolve() == Result::SUCCESS);
        CHECK(center.kind == Modules::RecordingPhaseCenter::Kind::FixedAzEl);
    }

    SECTION("passive scans need a finite parked direction once and remain passive") {
        SetEnvironment(graph, command + "source_name", "Stay put");
        REQUIRE(resolve() == Result::SUCCESS);
        CHECK(center.driftScan());
        CHECK(center.longitude == 2.0);
        CHECK(center.latitude == 0.2);
        SetEnvironment(graph, dish + "actual_az", 2.1);
        REQUIRE(resolve() == Result::SUCCESS);
        CHECK(center.longitude == 2.1);
        CHECK(center.latitude == 0.2);
        REQUIRE(env.clear(dish + "el") == Result::SUCCESS);
        CHECK(resolve() == Result::INCOMPLETE);
        SetEnvironment(graph, dish + "actual_el", std::numeric_limits<F64>::quiet_NaN());
        CHECK(resolve() == Result::ERROR);
        SetEnvironment(graph, dish + "actual_el", 0.4);
        REQUIRE(resolve() == Result::SUCCESS);
        CHECK(center.longitude == 2.1);
        CHECK(center.latitude == 0.4);
        SetEnvironment(graph, dish + "actual_az", 2.1001);
        SetEnvironment(graph, dish + "actual_el", 0.4001);
        CHECK(check() == Result::SUCCESS);
        SetEnvironment(graph, command + "az", 2.1);
        SetEnvironment(graph, command + "el", 0.4);
        CHECK(check() == Result::ERROR);
        REQUIRE(resolve() == Result::SUCCESS);
        REQUIRE(env.clear(command + "az") == Result::SUCCESS);
        CHECK(check() == Result::ERROR);
        REQUIRE(env.clear(command + "el") == Result::SUCCESS);
        CHECK(check() == Result::ERROR);
    }
    REQUIRE(graph.destroy() == Result::SUCCESS);
}

TEST_CASE("Commanded longitudes wrap and both axes are compared to their original values",
          "[stelline][uvh5_writer][fbh5_writer][module][phase_center]") {
    for (const bool drift : {false, true}) {
        CAPTURE(drift);
        Flowgraph graph;
        REQUIRE(graph.create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
        auto& env = graph.environment();
        const std::string prefix = "observation.phase_center.";
        const auto lon = prefix + (drift ? "az" : "ra");
        const auto lat = prefix + (drift ? "el" : "dec");
        SetEnvironment(graph, prefix + "source_name", drift ? "target" : "AzEl");
        SetEnvironment(graph, prefix + "mode", drift ? "driftscan" : "sidereal");
        SetEnvironment(graph, lon, 0.0);
        SetEnvironment(graph, lat, 0.0);
        Modules::RecordingPhaseCenter center;
        REQUIRE(Modules::ResolvePhaseCenter(env, "[TEST]", "1a", 0, center) == Result::SUCCESS);
        REQUIRE(center.driftScan() == drift);
        const auto check = [&] { return Modules::CheckPhaseCenter(env, "[TEST]", "1a", 16, center); };
        constexpr F64 turn = 2.0 * std::numbers::pi;
        SetEnvironment(graph, lon, turn);
        SetEnvironment(graph, lat, 1e-12);
        CHECK(check() == Result::SUCCESS);
        SetEnvironment(graph, lon, -turn + 8e-13);
        CHECK(check() == Result::SUCCESS);
        SetEnvironment(graph, lon, 1.1e-12);
        CHECK(check() == Result::ERROR);
        SetEnvironment(graph, lon, 0.0);
        SetEnvironment(graph, lat, -1.1e-12);
        CHECK(check() == Result::ERROR);
        SetEnvironment(graph, lat, turn);
        CHECK(check() == Result::ERROR);
        SetEnvironment(graph, lat, 0.0);
        SetEnvironment(graph, prefix + "source_name", "other");
        CHECK(check() == Result::ERROR);
        SetEnvironment(graph, prefix + "source_name", drift ? "target" : "AzEl");
        SetEnvironment(graph, prefix + "mode", drift ? "sidereal" : "driftscan");
        CHECK(check() == Result::ERROR);
        REQUIRE(graph.destroy() == Result::SUCCESS);
    }
}

TEST_CASE("UVH5 writer requires a positive RF duration before recording",
          "[stelline][uvh5_writer][module][validation][metadata]") {
    for (const bool zeroDuration : {false, true}) {
        auto module = BuildModule();
        auto input = WriterInput(DataType::CF32);
        REQUIRE(input.setAttribute("timestamp", U64{0}) == Result::SUCCESS);
        if (zeroDuration) {
            REQUIRE(input.setAttribute("duration", U64{0}) == Result::SUCCESS);
        }

        Modules::Uvh5Writer config;
        config.recording = true;
        REQUIRE(module->create("test", config, InputMap(std::move(input))) ==
                Result::ERROR);
        REQUIRE(module->state() == Module::State::ERRORED);
        REQUIRE(module->interface()->inputs().empty());
    }
}

TEST_CASE("UVH5 writer delegates missing inputs to the framework",
          "[stelline][uvh5_writer][module][validation][inputs]") {
    auto module = BuildModule();

    Modules::Uvh5Writer config;
    REQUIRE(module->create("test", config, {}) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->interface()->inputs() ==
            Module::Interface::EntryList{"input"});
}

TEST_CASE("UVH5 writer provider rejects unsupported dtypes during validation",
          "[stelline][uvh5_writer][module][validation][dtype]") {
    auto module = BuildModule();
    auto input = WriterInput(DataType::F32);

    Modules::Uvh5Writer config;
    REQUIRE(module->create("test", config, InputMap(std::move(input))) ==
            Result::ERROR);
    REQUIRE(module->interface()->inputs().empty());
}

TEST_CASE("UVH5 writer validates timestamp metadata with its exact type",
          "[stelline][uvh5_writer][module][validation][metadata]") {
    auto module = BuildModule();
    auto input = WriterInput(DataType::CF32);
    REQUIRE(input.setAttribute("timestamp", I64{0}) == Result::SUCCESS);
    REQUIRE(input.setAttribute("duration", U64{16}) == Result::SUCCESS);

    Modules::Uvh5Writer config;
    config.recording = true;
    REQUIRE(module->create("test", config, InputMap(std::move(input))) ==
            Result::ERROR);
    REQUIRE(module->interface()->inputs().empty());
    REQUIRE_FALSE(static_cast<const Modules::Uvh5Writer&>(module->config())
                      .recording);
}

TEST_CASE("UVH5 marks missing integrations and clears those flags for live data",
          "[stelline][uvh5_writer][module][timing]") {
    struct TestWriter : Modules::Uvh5WriterImpl {
        using Uvh5WriterImpl::metadata;
        using Uvh5WriterImpl::prepareIntegration;
        using Uvh5WriterImpl::uvh5File;
    } writer;

    std::array<F64, 2> times{};
    std::array<F64, 2> durations{};
    std::array<F64, 8> weights{};
    std::array<H5_bool_t, 8> flags{};
    auto& file = writer.uvh5File;
    file.header.Nbls = 2;
    file.header.Nfreqs = 1;
    file.header.Npols = 4;
    file.header.time_array = times.data();
    file.header.integration_time = durations.data();
    file.nsamples = weights.data();
    file.flags = flags.data();
    writer.metadata.packetTimestampOffset = 86400;
    writer.metadata.sampleTimespan = 0.125;

    REQUIRE(writer.prepareIntegration(2, 0.25, true) == Result::SUCCESS);
    constexpr F64 kJulianDateTolerance = 2e-9;
    constexpr F64 missingTime = 2440588.5 + 0.375 / 86400.0;
    for (const F64 time : times) {
        CHECK_THAT(time, Catch::Matchers::WithinAbs(missingTime, kJulianDateTolerance));
    }
    CHECK(durations == std::array<F64, 2>{0.25, 0.25});
    for (size_t index = 0; index < weights.size(); ++index) {
        CHECK(weights[index] == 0.0);
        CHECK(flags[index] == H5_TRUE);
    }

    REQUIRE(writer.prepareIntegration(4, 0.25, false) == Result::SUCCESS);
    constexpr F64 nextTime = 2440588.5 + 0.625 / 86400.0;
    for (const F64 time : times) {
        CHECK_THAT(time, Catch::Matchers::WithinAbs(nextTime, kJulianDateTolerance));
    }
    for (size_t index = 0; index < weights.size(); ++index) {
        CHECK(weights[index] == 8.0);
        CHECK(flags[index] == H5_FALSE);
    }
}
