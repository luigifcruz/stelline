#include "module_impl.hh"

#include <cmath>
#include <cstdlib>
#include <filesystem>

#include <hdf5.h>

#include <jetstream/memory/axis.hh>
#include "jetstream/platform.hh"

#include "../helpers.hh"
#include "../metadata.hh"
#include "../phase_center.hh"

extern "C" {
#include "filterbankc99.h"
#include "h5dsc99/h5_dataspace.h"
}

namespace Jetstream::Modules {

Result Fbh5ReaderImpl::validate() {
    const auto& config = *candidate();

    if (config.batchSize == 0) {
        // TODO if zero, just read everything...
        JST_ERROR("[MODULE_FBH5_READER] The 'batchSize' must be positive.");
        return Result::ERROR;
    }
    return Result::SUCCESS;
}

Result Fbh5ReaderImpl::define() {
    JST_CHECK(defineInterfaceOutput("signal"));
    JST_CHECK(defineInterfaceOutput("mask"));

    return Result::SUCCESS;
}

Result Fbh5ReaderImpl::publishMetadata(const filterbank_header_t* header) {
    TelescopeInfo info;
    info.name = std::to_string(header->telescope_id);
    info.coordinates.latitude = 0.0;
    info.coordinates.longitude = 0.0;
    info.coordinates.altitude = 0.0;
    info.iers.ut1_utc = 0.0;

    ObservationTuning tuning;
    tuning.name = "Unknown";
    ObservationBand band;
    for (size_t channel = 0; channel < header->nchans; channel++) {
        band.frequency_start = header->fch1 + (channel-0.5)*header->foff;
        band.frequency_stop = band.frequency_start + header->foff;
        band.channel_start = channel;
        band.channel_stop = channel+1;
        tuning.bands.push_back(band);
    }

    // filterbank data is typically a beam, wrap it as a single antenna
    AntennaDetails ant;
    ant.name = std::to_string(header->ibeam);
    ant.number = header->ibeam;
    ant.diameter = 0.0;
    ant.position.x = 0.0;
    ant.position.y = 0.0;
    ant.position.z = 0.0;
    auto& pointing = ant.pointing;
    pointing.source_name = *header->source_name ? header->source_name : "Unknown";
    pointing.mode = ParkedSource(pointing.source_name) ? "driftscan" : "sidereal";
    const hid_t data = fbh5File.ds_data.D_id;
    char modeKey[] = "phase_center_mode";
    if (H5Aexists(data, modeKey) > 0) {
        char* mode = H5DSread_string(data, modeKey);
        if (!mode) {
            JST_ERROR("[MODULE_FBH5_READER] Could not read the phase center mode.");
            return Result::ERROR;
        }
        pointing.mode = mode;
        std::free(mode);
        if (pointing.mode != "sidereal" && pointing.mode != "driftscan") {
            JST_ERROR("[MODULE_FBH5_READER] Unknown phase center mode '{}'.", pointing.mode);
            return Result::ERROR;
        }
    }
    if (H5Aexists(data, "src_raj") > 0 && H5Aexists(data, "src_dej") > 0 &&
        std::isfinite(header->src_raj) && std::isfinite(header->src_dej)) {
        pointing.ra = header->src_raj * M_PI / 12.0;
        pointing.dec = header->src_dej * M_PI / 180.0;
    }
    if (pointing.mode == "driftscan" && H5Aexists(data, "az_start") > 0 && H5Aexists(data, "za_start") > 0 &&
        std::isfinite(header->az_start) && std::isfinite(header->za_start) &&
        header->az_start != -1.0 && header->za_start != -1.0) {
        pointing.az = header->az_start * M_PI / 180.0;
        pointing.el = (90.0 - header->za_start) * M_PI / 180.0;
    }
    JST_CHECK(PublishPhaseCenter(*environment(), pointing));

    ant.tunings.push_back(tuning);
    info.antennas.push_back(ant);

    if (environment()->set("observatory", info) != Result::SUCCESS) {
        JST_ERROR("[MODULE_FBH5_READER] Could not publish 'observatory' nested environment value.");
        return Result::INCOMPLETE;
    }

    return Result::SUCCESS;
}

Result Fbh5ReaderImpl::create() {
    outputs()["signal"].produced(name(), "signal", buffer);
    outputs()["mask"].produced(name(), "mask", mask);

    batchCount.publish(0);
    currentBatchIndex.publish(0);
    currentBandwidth.publish(0.0f);
    bytesSinceLastMeasurement = 0;
    lastMeasurementTime = std::chrono::steady_clock::now();

    if (filepath.empty()) {
        JST_ERROR("[MODULE_FBH5_READER] File path is empty.");
        return Result::INCOMPLETE;
    }

    std::filesystem::path filePathNorm = std::filesystem::u8path(filepath);

    if (!std::filesystem::exists(filePathNorm)) {
        JST_ERROR("[MODULE_FBH5_READER] File '{}' does not exist.", filepath);
        return Result::INCOMPLETE;
    }


    // Suppress HDF5 automatic error printing — we handle errors manually.
    H5Eset_auto(H5E_DEFAULT, nullptr, nullptr);

    // Open the file read-only with the default (POSIX) VFD — no GDS required.
    fbh5File = filterbank_h5_access_file_explicit(
        filePathNorm.c_str(),
        faplId
    );
    if (fbh5File.file_id == H5I_INVALID_HID) {
        JST_ERROR("[MODULE_FBH5_READER] Cannot open file '{}'.", filepath);
        return Result::INCOMPLETE;
    }
    JST_CHECK(publishMetadata(&fbh5File.header));
    if (fbh5File.ds_data.dims[0] == 0) {
        JST_ERROR("[MODULE_FBH5_READER] Zero spectra available, file is effectively empty.");
        return Result::ERROR;
    }
    if (batchSize > fbh5File.ds_data.dims[0]) {
        JST_INFO("[MODULE_FBH5_READER] Clamping batchSize from ({}) to the total number of spectra available: {}.",
            batchSize,
            fbh5File.ds_data.dims[0]
        );
        batchSize = fbh5File.ds_data.dims[0];
    }
    if (fbh5File.ds_data.dims[0] % batchSize != 0) {
        JST_ERROR("[MODULE_FBH5_READER] BatchSize must be an integer factor of the total number of spectra available: {}.",
            fbh5File.ds_data.dims[0]
        );
        return Result::ERROR;
    }

    filterbank_h5_change_access_chunking(
        &fbh5File,
        batchSize, // nof time indices
        0, // shorthand for all IF
        0 // shorthand for all chans
    );

    JST_INFO("[MODULE_FBH5_READER] Opened '{}' — dim_chunks=[{}/{},{},{}].",
             filepath,
             batchSize,
             fbh5File.ds_data.dims[0], fbh5File.ds_data.dims[1], fbh5File.ds_data.dims[2]
             );
    batchCount.publish(fbh5File.ds_data.dims[0]/batchSize);

    DataType dataType;
    int nbits = H5Tget_size(fbh5File.ds_data.Tmem_id)*8; // distrust fbh5File.header.nbits
    switch (nbits) {
        case 32:
            dataType = DataType::F32;
            break;
        case 64:
            dataType = DataType::F64;
            break;
        default:
            JST_ERROR("[MODULE_FBH5_READER] Unsupported number of bits in '{}': {}.",
                      filepath,
                      nbits
                      );
            return Result::ERROR;
    }
    JST_CHECK(buffer.create(device(), dataType, {fbh5File.ds_data.dimchunks[0], fbh5File.ds_data.dimchunks[1], fbh5File.ds_data.dims[2]}));
    if (buffer.sizeBytes() != H5DSsize(&fbh5File.ds_data)) {
        JST_ERROR("[MODULE_FBH5_READER] Signal buffer byte size is incorrect.");
        return Result::ERROR;
    }
    JST_CHECK(SetSignalAxes(buffer, {.sample = Index{0}, .channel = Index{2}}));
    fbh5File.data = const_cast<void*>(buffer.data());

    JST_CHECK(mask.create(device(), DataType::U8, {fbh5File.ds_mask.dimchunks[0], fbh5File.ds_mask.dimchunks[1], fbh5File.ds_mask.dims[2]}));
    if (mask.sizeBytes() != H5DSsize(&fbh5File.ds_mask)) {
        JST_ERROR("[MODULE_FBH5_READER] Signal mask byte size is incorrect.");
        return Result::ERROR;
    }
    JST_CHECK(SetSignalAxes(mask, {.sample = Index{0}, .channel = Index{2}}));
    fbh5File.mask = (uint8_t*) mask.data();

    return Result::SUCCESS;
}

Result Fbh5ReaderImpl::destroy() {
    if (fbh5File.ds_data.D_id >= 0) {
        filterbank_h5_close(&fbh5File);
    }
    if (faplOpen) {
        JST_HDF5_CHECK(H5Pclose(faplId), [&] {
            JST_ERROR("[MODULE_FBH5_READER] Failed to close the HDF5 file access property list. Error {}.", err);
        });
        faplOpen = false;
        faplId = H5P_DEFAULT;
    }

    currentBandwidth.publish(0.0f);
    bytesSinceLastMeasurement = 0;

    fbh5File = {0};
    return Result::SUCCESS;
}

Result Fbh5ReaderImpl::reconfigure() {
    // the faplId is different between CPU and CUDA implementations
    return Result::RECREATE;
}

Result Fbh5ReaderImpl::hasPendingCompute() {
    return fbh5File.ds_data.D_id >= 0 && playing ? Result::SUCCESS : Result::TIMEOUT;
}

U64 Fbh5ReaderImpl::getCurrentBatchIndex() const {
    return currentBatchIndex.get();
}

U64 Fbh5ReaderImpl::getBatchCount() const {
    return batchCount.get();
}

F32 Fbh5ReaderImpl::getCurrentBandwidth() const {
    return currentBandwidth.get();
}

void Fbh5ReaderImpl::updateBandwidth(const U64 deltaBytes) {
    constexpr double kBandwidthMeasurementPeriodSeconds = 0.10;
    constexpr double kBandwidthEmaAlpha = 0.3;

    bytesSinceLastMeasurement += deltaBytes;

    const auto now = std::chrono::steady_clock::now();
    const double elapsedSeconds = std::chrono::duration<double>(now - lastMeasurementTime).count();
    if (elapsedSeconds < kBandwidthMeasurementPeriodSeconds) {
        return;
    }

    const double instantBandwidth = static_cast<double>(bytesSinceLastMeasurement) /
                                    static_cast<double>(JST_MB) /
                                    elapsedSeconds;
    const double smoothedBandwidth = kBandwidthEmaAlpha * instantBandwidth +
                                     (1.0 - kBandwidthEmaAlpha) * currentBandwidth.get();
    currentBandwidth.publish(static_cast<F32>(smoothedBandwidth));

    bytesSinceLastMeasurement = 0;
    lastMeasurementTime = now;
}

}  // namespace Jetstream::Modules
