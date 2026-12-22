#ifndef STELLINE_UVH5_WRITER_MODULE_IMPL_HH
#define STELLINE_UVH5_WRITER_MODULE_IMPL_HH

#include <array>
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

#include <hdf5.h>

extern "C" {
#include "uvh5.h"
}

#include <stelline/uvh5_writer/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

#include "../phase_center.hh"
#include "../recording_source.hh"
#include "../recording_timeline.hh"

namespace Jetstream::Modules {

constexpr U64 kExpectedRank = 4;
constexpr U64 kTimeAxis = 0;
constexpr U64 kBaselineAxis = 1;
constexpr U64 kFrequencyAxis = 2;
constexpr U64 kPolarizationAxis = 3;

constexpr U64 kExpectedTimeCount = 1;
constexpr U64 kExpectedPolarizationCount = 4;
constexpr const char* kObservationPolarization = "xy";

struct Uvh5AntennaInfo {
    std::string name;
    U64 number = 0;
    F64 diameter = 0.0;
    std::array<F64, 3> position = {0.0, 0.0, 0.0};
};

struct Uvh5EarthOrientation {
    F64 pmXArcsec = 0.0;
    F64 pmYArcsec = 0.0;
    F64 ut1Utc = 0.0;
};

struct Uvh5Metadata {
    std::string telescopeName;
    F64 latitude = 0.0;
    F64 longitude = 0.0;
    F64 altitude = 0.0;

    std::vector<Uvh5AntennaInfo> antennas;

    F64 instanceBandCenter = 0.0;
    F64 instanceBandwidth = 0.0;
    U64 instanceChannelCount = 0;

    RecordingPhaseCenter phaseCenter;

    U64 packetTimestampOffset = 0;
    F64 sampleTimespan = 0.0;

    bool valid = false;
};

struct Uvh5WriterImpl : public Module::Impl, public DynamicConfig<Uvh5Writer> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;
    Result reconfigure() override;

    F64 getBandwidthMBps();
    F64 getTotalDataWrittenMb() const;
    U64 getChunkCounter() const;

 protected:
    Result loadMetadata(U64 timestamp);
    Result loadEarthOrientation(U64 timestamp, Uvh5EarthOrientation& iers);
    Result refreshDynamicMetadata(U64 timestamp, Uvh5EarthOrientation& iers);
    Result prepareIntegration(U64 timestamp, F64 durationSeconds, bool missing);
    void updateBandwidth(const U64 deltaBytes);
    Result publishRecording(const BlockTiming& firstBlock);

    Shape validatedExpectedShape;
    DataType validatedInputDataType = DataType::None;

    Shape expectedShape;
    DataType inputDataType = DataType::None;

    Uvh5Metadata metadata;
    RecordingSource source;
    std::filesystem::path partialPath;

    hid_t faplId = -1;
    bool faplOpen = false;
    UVH5_file_t uvh5File = {};
    bool headerAllocated = false;
    bool openAttempted = false;
    bool fileOpen = false;
    RecordingTimeline timeline;


    Tools::Snapshot<U64> bytesWritten{0};
    Tools::Snapshot<U64> chunkCounter{0};
    I64 bytesSinceLastMeasurement = 0;
    Tools::Snapshot<F64> bandwidthMBps{0.0};
    std::chrono::time_point<std::chrono::steady_clock> lastMeasurementTime;
};

}  // namespace Jetstream::Modules

#endif  // STELLINE_UVH5_WRITER_MODULE_IMPL_HH
