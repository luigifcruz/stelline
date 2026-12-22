#include <catch2/catch_test_macros.hpp>

#include "helpers.hh"
#include "module_impl.hh"

using namespace Jetstream;
using namespace Jetstream::Testing;

TEST_CASE("UVH5 playback replaces the previous frame's coordinates when the catalog ID changes",
          "[stelline][uvh5_reader][module][phase_center]") {
    struct TestReader : Modules::Uvh5ReaderImpl {
        using Uvh5ReaderImpl::publishMetadata;
    };
    auto graph = std::make_shared<Flowgraph>();
    REQUIRE(graph->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    auto env = std::shared_ptr<Flowgraph::Environment>(graph, &graph->environment());
    auto context = std::make_shared<Module::Context>(nullptr, nullptr, env, nullptr);
    auto reader = std::make_shared<TestReader>();
    Module module(DeviceType::CPU, RuntimeType::NATIVE, "test", reader, context, nullptr, nullptr);

    char name[] = "Test";
    char altaz[] = "altaz";
    UVH5_phase_center_t catalog[2] = {};
    catalog[0].type = UVH5_PHASE_CENTER_SIDEREAL;
    catalog[0].lon = 1.25;
    catalog[0].lat = -0.5;
    catalog[1].type = UVH5_PHASE_CENTER_DRIFTSCAN;
    catalog[1].lon = 2.1;
    catalog[1].lat = 0.75;
    int id = 0;
    UVH5_header_t header = {};
    header.telescope_name = name;
    header.phase_center_catalog = catalog;
    header._phase_center_catalog_length = 2;
    header.phase_center_id_array = &id;
    const auto check = [&](bool drift) {
        REQUIRE(reader->publishMetadata(&header, true) == Result::SUCCESS);
        TextValue mode;
        REQUIRE(env->tryGet("observation.phase_center.mode", mode));
        CHECK(mode.value == (drift ? "driftscan" : "sidereal"));
        RealValue angle;
        REQUIRE(env->tryGet(drift ? "observation.phase_center.az" : "observation.phase_center.ra", angle));
        CHECK(angle.value == catalog[id].lon);
        REQUIRE(env->tryGet(drift ? "observation.phase_center.el" : "observation.phase_center.dec", angle));
        CHECK(angle.value == catalog[id].lat);
        CHECK_FALSE(env->has(drift ? "observation.phase_center.ra" : "observation.phase_center.az"));
        CHECK_FALSE(env->has(drift ? "observation.phase_center.dec" : "observation.phase_center.el"));
    };
    check(false);
    id = 1;
    check(true);
    id = 0;
    check(false);
    catalog[0].frame = altaz;
    check(true);
    catalog[0].frame = nullptr;
    catalog[0].type = UVH5_PHASE_CENTER_UNPROJECTED;
    REQUIRE(reader->publishMetadata(&header, true) == Result::SUCCESS);
    for (const auto* field : {"mode", "source_name", "ra", "dec", "az", "el"}) {
        CHECK_FALSE(env->has(std::string("observation.phase_center.") + field));
    }
    id = 2;
    CHECK(reader->publishMetadata(&header, true) == Result::ERROR);
    REQUIRE(graph->destroy() == Result::SUCCESS);
}
