#pragma once

#include <array>
#include <optional>
#include <string>
#include <jetstream/flowgraph_environment.hh>
#include <jetstream/memory/types.hh>
#include <jetstream/parser.hh>

namespace Jetstream::Modules {

struct ObservationBand {
    F64 frequency_start;
    F64 frequency_stop;
    U64 channel_start;
    U64 channel_stop;
    
    JST_SERDES(frequency_start, frequency_stop, channel_start, channel_stop);
};

struct ObservationTuning {
    std::string name;
    std::vector<ObservationBand> bands;

    JST_SERDES(name, bands);
};

struct AntennaCoordinates {
    F64 x;
    F64 y;
    F64 z;

    JST_SERDES(x, y, z);
};

struct AntennaPointing {
    std::optional<F64> ra;
    std::optional<F64> dec;
    std::optional<F64> az;
    std::optional<F64> el;
    std::string source_name;
    std::string mode;

    JST_SERDES(ra, dec, az, el, source_name, mode);
};

// Environment keys are exact strings. Keep the nested observatory metadata
// and publish the individual Nexus keys, removing axes from the previous frame.
inline Result PublishPhaseCenter(Flowgraph::Environment& env, const AntennaPointing& pointing) {
    Parser::Map fields;
    if (!pointing.mode.empty()) {
        JST_CHECK(pointing.serialize(fields));
    }
    for (const auto* field : {"source_name", "mode", "ra", "dec", "az", "el"}) {
        const std::string key = std::string("observation.phase_center.") + field;
        if (fields.contains(field)) {
            JST_CHECK(env.set(key, Parser::Map{{"value", fields.at(field)}}));
        } else {
            JST_CHECK(env.clear(key));
        }
    }
    return Result::SUCCESS;
}

struct AntennaDetails {
    std::string name;
    U64 number;
    F32 diameter;
    AntennaCoordinates position;
    AntennaPointing pointing;
    std::vector<ObservationTuning> tunings;

    JST_SERDES(name, number, diameter, position, pointing, tunings);
};

struct ObservationFengine {
    // U64 synctime;
    F64 sample_period;
    
    JST_SERDES(/* synctime, */sample_period);
};

struct ObservationIers {
    // F64 pm_x_arcsec;
    // F64 pm_y_arcsec;
    F64 ut1_utc;
    
    JST_SERDES(/* pm_x_arcsec, pm_y_arcsec, */ut1_utc);
};

struct TelescopeCoordinates {
    F64 latitude;
    F64 longitude;
    F32 altitude;

    JST_SERDES(latitude, longitude, altitude);
};

struct TelescopeInfo {
    std::string name;
    TelescopeCoordinates coordinates;
    std::vector<AntennaDetails> antennas;
    ObservationIers iers;

    JST_SERDES(name, coordinates, antennas, iers);
};

}
