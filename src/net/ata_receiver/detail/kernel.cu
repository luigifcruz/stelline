#include "kernel.hh"

#include <cuda/std/complex>

namespace Jetstream::Modules {

namespace {

using U64 = std::uint64_t;

template<typename DstType>
__device__ DstType convertSample(const cuda::std::complex<int8_t>& value);

template<>
__device__ cuda::std::complex<int8_t> convertSample(const cuda::std::complex<int8_t>& value) {
    return value;
}

template<>
__device__ cuda::std::complex<float> convertSample(const cuda::std::complex<int8_t>& value) {
    return cuda::std::complex<float>(static_cast<float>(value.real()), static_cast<float>(value.imag()));
}

template<typename DstType>
__global__ void AtaScatterKernel(const void* const* inputs,
                                 void* const* outputs,
                                 U64 numberOfPackets,
                                 AtaReceiverBlockGeometry totalShape,
                                 AtaReceiverBlockGeometry partialShape) {
    const U64 idx = static_cast<U64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numberOfPackets) {
        return;
    }

    const U64 tChannels = totalShape.numberOfChannels;
    const U64 tSamples = totalShape.numberOfSamples;
    const U64 tPolarizations = totalShape.numberOfPolarizations;

    const U64 pAntennas = partialShape.numberOfAntennas;
    const U64 pChannels = partialShape.numberOfChannels;
    const U64 pSamples = partialShape.numberOfSamples;
    const U64 pPolarizations = partialShape.numberOfPolarizations;

    const auto* src = reinterpret_cast<const cuda::std::complex<int8_t>*>(inputs[idx]);
    auto* dst = reinterpret_cast<DstType*>(outputs[idx]);

    for (U64 antenna = 0; antenna < pAntennas; antenna++) {
        for (U64 channel = 0; channel < pChannels; channel++) {
            for (U64 sample = 0; sample < pSamples; sample++) {
                for (U64 polarization = 0; polarization < pPolarizations; polarization++) {
                    const U64 srcOffset = antenna * pChannels * pSamples * pPolarizations +
                                          channel * pSamples * pPolarizations +
                                          sample * pPolarizations +
                                          polarization;
                    const U64 dstOffset = antenna * tChannels * tSamples * tPolarizations +
                                          channel * tSamples * tPolarizations +
                                          sample * tPolarizations +
                                          polarization;

                    dst[dstOffset] = convertSample<DstType>(src[srcOffset]);
                }
            }
        }
    }
}

constexpr unsigned kThreadsPerPacket = 256;

// One CTA per dual-polarization packet. The destination already includes the
// antenna, channel and time offsets. A 96 MHz row fills one warp; the entire
// 16 MHz packet is a single contiguous row.
template<typename DstType, unsigned Channels, unsigned Samples>
__global__ void ScatterPacket(const void* const* inputs,
                              void* const* outputs,
                              U64 channelStride) {
    constexpr unsigned rowWidth = Samples * 2;
    const auto* src = static_cast<const cuda::std::complex<int8_t>*>(inputs[blockIdx.x]);
    auto* dst = static_cast<DstType*>(outputs[blockIdx.x]);
    for (unsigned i = threadIdx.x; i < Channels * rowWidth; i += kThreadsPerPacket) {
        const U64 dstOffset = (i / rowWidth) * channelStride + i % rowWidth;
        dst[dstOffset] = convertSample<DstType>(src[i]);
    }
}

template<typename DstType>
cudaError_t LaunchTypedScatter(const void* const* inputs,
                               void* const* outputs,
                               U64 numberOfPackets,
                               const AtaReceiverBlockGeometry& totalShape,
                               const AtaReceiverBlockGeometry& partialShape,
                               cudaStream_t stream) {
    const bool singleAntennaDualPol = partialShape.numberOfAntennas == 1 &&
                                      partialShape.numberOfPolarizations == 2 &&
                                      totalShape.numberOfPolarizations == 2;
    const U64 channelStride = totalShape.numberOfSamples * totalShape.numberOfPolarizations;
    if (singleAntennaDualPol && partialShape.numberOfChannels == 96 && partialShape.numberOfSamples == 16) {
        ScatterPacket<DstType, 96, 16><<<numberOfPackets, kThreadsPerPacket, 0, stream>>>(
            inputs, outputs, channelStride);
    } else if (singleAntennaDualPol && partialShape.numberOfChannels == 1 && partialShape.numberOfSamples == 512) {
        ScatterPacket<DstType, 1, 512><<<numberOfPackets, kThreadsPerPacket, 0, stream>>>(
            inputs, outputs, channelStride);
    } else {
        const dim3 threadsPerBlock(256, 1, 1);
        const dim3 blocksPerGrid((numberOfPackets + threadsPerBlock.x - 1) / threadsPerBlock.x, 1, 1);
        AtaScatterKernel<DstType><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
            inputs, outputs, numberOfPackets, totalShape, partialShape);
    }
    return cudaGetLastError();
}

}  // namespace

cudaError_t LaunchAtaScatterKernel(const void* const* inputs,
                                   void* const* outputs,
                                   U64 numberOfPackets,
                                   const AtaReceiverBlockGeometry& totalShape,
                                   const AtaReceiverBlockGeometry& partialShape,
                                   const std::string& outputType,
                                   cudaStream_t stream) {
    if (outputType == "CI8") {
        return LaunchTypedScatter<cuda::std::complex<int8_t>>(
            inputs, outputs, numberOfPackets, totalShape, partialShape, stream);
    }

    if (outputType == "CF32") {
        return LaunchTypedScatter<cuda::std::complex<float>>(
            inputs, outputs, numberOfPackets, totalShape, partialShape, stream);
    }

    return cudaErrorNotSupported;
}

}  // namespace Jetstream::Modules
