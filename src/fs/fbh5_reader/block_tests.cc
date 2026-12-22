#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstring>

#include <jetstream/flowgraph_view.hh>
#include <stelline/fbh5_reader/block.hh>

#include "helpers.hh"
#include "module_impl.hh"
#include "../helpers.hh"

using namespace Jetstream;
using namespace Jetstream::Testing;

namespace {

void WriteFilterbank(const std::filesystem::path& path, const char* source, const char* mode = nullptr) {
    filterbank_h5_file_t file = {};
    file.header.nchans = file.nchans_per_write = 2;
    file.header.nifs = file.header.nbeams = 1;
    file.header.src_raj = 6.0;
    file.header.src_dej = -30.0;
    file.header.az_start = 180.0;
    file.header.za_start = 60.0;
    std::strcpy(file.header.source_name, source);
    REQUIRE(filterbank_h5_open_explicit(path.c_str(), &file, H5Tcopy(H5T_IEEE_F32LE), H5P_DEFAULT) == 0);
    if (mode) {
        REQUIRE(Modules::WriteRecordingString(file.ds_data.D_id, false, "phase_center_mode", mode) >= 0);
    }
    filterbank_h5_alloc(&file);
    filterbank_h5_clear_alloc(&file);
    REQUIRE(filterbank_h5_write(&file) == 0);
    filterbank_h5_free(&file);
    filterbank_h5_close(&file);
}

}  // namespace

TEST_CASE("Legacy FBH5 playback converts hours and degrees without treating start angles as a scan mode",
          "[stelline][fbh5_reader][block][phase_center]") {
    BackendGuard guard;
    Backend::Config config;
    config.headless = true;
    REQUIRE(Backend::Initialize<DeviceType::CPU>(config) == Result::SUCCESS);
    const ScratchDirectory scratch;
    for (const bool parked : {false, true}) {
        CAPTURE(parked);
        const auto path = scratch.path / (parked ? "parked.fbh5" : "tracked.fbh5");
        const char* source = parked ? "AzEl" : "3C48";
        WriteFilterbank(path, source);

        Flowgraph graph;
        REQUIRE(graph.create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
        Blocks::Fbh5Reader reader;
        reader.filepath = path.string();
        reader.batchSize = 1;
        REQUIRE(graph.blockCreate("reader", reader, {}, DeviceType::CPU) == Result::SUCCESS);
        auto& env = graph.environment();
        TextValue text;
        REQUIRE(env.tryGet("observation.phase_center.mode", text));
        CHECK(text.value == (parked ? "driftscan" : "sidereal"));
        REQUIRE(env.tryGet("observation.phase_center.source_name", text));
        CHECK(text.value == source);
        RealValue angle;
        REQUIRE(env.tryGet("observation.phase_center.ra", angle));
        CHECK_THAT(angle.value, Catch::Matchers::WithinAbs(M_PI / 2.0, 1e-14));
        REQUIRE(env.tryGet("observation.phase_center.dec", angle));
        CHECK_THAT(angle.value, Catch::Matchers::WithinAbs(-M_PI / 6.0, 1e-14));
        CHECK(env.has("observation.phase_center.az") == parked);
        CHECK(env.has("observation.phase_center.el") == parked);
        REQUIRE(graph.blockDestroy("reader", false) == Result::SUCCESS);
        REQUIRE(graph.destroy() == Result::SUCCESS);
    }
}

TEST_CASE("FBH5 playback rejects an unknown phase center mode before publishing metadata",
          "[stelline][fbh5_reader][block][phase_center]") {
    BackendGuard guard;
    Backend::Config config;
    config.headless = true;
    REQUIRE(Backend::Initialize<DeviceType::CPU>(config) == Result::SUCCESS);
    const ScratchDirectory scratch;
    const auto path = scratch.path / "unknown-mode.fbh5";
    WriteFilterbank(path, "AzEl", "unknown");

    Flowgraph graph;
    REQUIRE(graph.create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    Blocks::Fbh5Reader reader;
    reader.filepath = path.string();
    REQUIRE(graph.blockCreate("reader", reader, {}, DeviceType::CPU) == Result::SUCCESS);
    Flowgraph::View::BlockData state;
    REQUIRE(graph.view().block("reader", state) == Result::SUCCESS);
    CHECK(state.state == Block::State::Errored);
    CHECK(state.diagnostic == "[MODULE_FBH5_READER] Unknown phase center mode 'unknown'.");
    CHECK_FALSE(graph.environment().has("observation.phase_center.mode"));
    CHECK_FALSE(graph.environment().has("observatory"));
    REQUIRE(graph.blockDestroy("reader", false) == Result::SUCCESS);
    REQUIRE(graph.destroy() == Result::SUCCESS);
}
