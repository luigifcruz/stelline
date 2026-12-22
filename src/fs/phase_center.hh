#pragma once

#include <cmath>
#include <numbers>
#include <optional>
#include <string>
#include <utility>

#include <jetstream/flowgraph_environment.hh>
#include <jetstream/logger.hh>
#include <jetstream/parser.hh>
#include <jetstream/types.hh>

namespace Jetstream::Modules {

struct RecordingPhaseCenter {
    enum class Kind { Sidereal, FixedAzEl, Passive, LegacySidereal, LegacyDrift };

    Kind kind = Kind::Sidereal;
    std::string sourceName;
    F64 longitude = 0.0;  // RA or azimuth, radians
    F64 latitude = 0.0;   // Dec or elevation, radians

    bool legacy() const {
        return kind == Kind::LegacySidereal || kind == Kind::LegacyDrift;
    }

    bool driftScan() const {
        return kind != Kind::Sidereal && kind != Kind::LegacySidereal;
    }

    bool commandedCoordinates() const {
        return kind == Kind::Sidereal || kind == Kind::FixedAzEl;
    }
};

// Legacy FBH5 snapshots may have only an equatorial position, even for a
// parked source. Their horizontal start angles are optional header fields.
enum class LegacyDriftPolicy { RequirePointing, OptionalStartAngles };

inline bool ParkedSource(const std::string& name) {
    return name == "AzEl" || name == "Stay put";
}

inline bool HasCommandedPhaseCenter(const Flowgraph::Environment& env, const U64 timestamp) {
    for (const auto* key : {"observation.phase_center.source_name", "observation.phase_center.mode",
                            "observation.phase_center.ra", "observation.phase_center.dec",
                            "observation.phase_center.az", "observation.phase_center.el"}) {
        if (env.has(key, timestamp)) {
            return true;
        }
    }
    return false;
}

inline Result ReadPhaseAngle(const Flowgraph::Environment& env, const char* tag,
                             const std::string& key, const U64 timestamp, F64& angle) {
    struct {
        std::optional<F64> value;
        JST_SERDES(value);
    } real;
    if (!env.tryGet(key, real, timestamp) || !real.value) {
        JST_ERROR("{} Missing required '{}' environment value.", tag, key);
        return Result::INCOMPLETE;
    }
    if (!std::isfinite(*real.value)) {
        JST_ERROR("{} Invalid '{}' environment value.", tag, key);
        return Result::ERROR;
    }
    angle = *real.value;
    return Result::SUCCESS;
}

inline std::string HorizontalReadback(const Flowgraph::Environment& env, const std::string& pointing,
                                      const char* axis, const U64 timestamp) {
    const auto actual = pointing + "actual_" + axis;
    return env.has(actual, timestamp) ? actual : pointing + axis;
}

// On refresh, validate the pinned identity before looking up any coordinates.
// Encoder readings establish a direction once and are never tracking commands.
inline Result ResolvePhaseCenter(const Flowgraph::Environment& env, const char* tag,
                                 const std::string& antenna, const U64 timestamp,
                                 RecordingPhaseCenter& center,
                                 LegacyDriftPolicy legacyDrift = LegacyDriftPolicy::RequirePointing,
                                 const RecordingPhaseCenter* pinned = nullptr) {
    using Kind = RecordingPhaseCenter::Kind;
    const bool legacy = !HasCommandedPhaseCenter(env, timestamp);
    if (pinned && legacy != pinned->legacy()) {
        JST_ERROR("{} Phase center namespace changed at timestamp {}.", tag, timestamp);
        return Result::ERROR;
    }
    const std::string pointing = "observatory.antenna." + antenna + ".pointing.";
    const std::string prefix = legacy ? pointing : "observation.phase_center.";
    struct {
        std::string value;
        JST_SERDES(value);
    } source, mode;
    if (!legacy && env.has(prefix + "mode", timestamp) && !env.tryGet(prefix + "mode", mode, timestamp)) {
        JST_ERROR("{} Invalid phase center mode.", tag);
        return Result::ERROR;
    }
    if (!mode.value.empty() && mode.value != "sidereal" && mode.value != "driftscan") {
        JST_ERROR("{} Unknown phase center mode '{}'.", tag, mode.value);
        return Result::ERROR;
    }
    if (!env.tryGet(prefix + "source_name", source, timestamp) || source.value.empty()) {
        JST_ERROR("{} Missing required '{}source_name' environment value.", tag, prefix);
        return Result::INCOMPLETE;
    }
    center.sourceName = source.value;
    const bool drift = mode.value.empty() ? ParkedSource(center.sourceName) : mode.value == "driftscan";
    if (legacy) {
        center.kind = drift ? Kind::LegacyDrift : Kind::LegacySidereal;
    } else if (!drift) {
        center.kind = Kind::Sidereal;
    } else {
        center.kind = env.has(prefix + "az", timestamp) || env.has(prefix + "el", timestamp)
                          ? Kind::FixedAzEl : Kind::Passive;
    }
    if (pinned) {
        if (center.kind != pinned->kind || center.sourceName != pinned->sourceName) {
            JST_ERROR("{} Phase center source or mode changed at timestamp {}.", tag, timestamp);
            return Result::ERROR;
        }
        if (!center.commandedCoordinates()) {
            return Result::SUCCESS;
        }
    }

    if (center.kind == Kind::LegacyDrift && legacyDrift == LegacyDriftPolicy::OptionalStartAngles) {
        // The filterbank writer reads these alongside its other optional angles.
        return Result::SUCCESS;
    }
    if (!drift) {
        JST_CHECK(ReadPhaseAngle(env, tag, prefix + "ra", timestamp, center.longitude));
        JST_CHECK(ReadPhaseAngle(env, tag, prefix + "dec", timestamp, center.latitude));
    } else {
        for (const auto& [axis, angle] : {std::pair{"az", &center.longitude}, std::pair{"el", &center.latitude}}) {
            const auto key = center.kind == Kind::Passive ? HorizontalReadback(env, pointing, axis, timestamp)
                                                          : prefix + axis;
            if (!env.has(key, timestamp)) {
                JST_ERROR("{} Missing required '{}' environment value for a parked antenna.", tag, key);
                return Result::INCOMPLETE;
            }
            JST_CHECK(ReadPhaseAngle(env, tag, key, timestamp, *angle));
        }
    }
    return Result::SUCCESS;
}

inline Result CheckPhaseCenter(const Flowgraph::Environment& env, const char* tag,
                               const std::string& antenna, const U64 timestamp,
                               const RecordingPhaseCenter& pinned) {
    constexpr F64 kTolerance = 1e-12;
    RecordingPhaseCenter current;
    if (ResolvePhaseCenter(env, tag, antenna, timestamp, current, LegacyDriftPolicy::RequirePointing,
                           &pinned) != Result::SUCCESS) {
        JST_ERROR("{} Phase center changed or unavailable at timestamp {}. Start a new recording.", tag, timestamp);
        return Result::ERROR;
    }
    if (!pinned.commandedCoordinates()) {
        return Result::SUCCESS;
    }
    const F64 deltaLon = std::remainder(current.longitude - pinned.longitude, 2.0 * std::numbers::pi);
    const F64 deltaLat = current.latitude - pinned.latitude;
    if (std::abs(deltaLon) <= kTolerance && std::abs(deltaLat) <= kTolerance) {
        return Result::SUCCESS;
    }
    JST_ERROR("{} Phase center coordinates changed at timestamp {}. Start a new recording.", tag, timestamp);
    return Result::ERROR;
}

}  // namespace Jetstream::Modules
