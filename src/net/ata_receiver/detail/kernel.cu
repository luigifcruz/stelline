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

constexpr unsigned kRowWidth = 16 * 2;
constexpr unsigned kWarpsPerPacket = 8;

// One CTA per [1, 96, 16, 2] CI8 packet. The destination already includes the
// antenna, channel and time offsets. Each warp copies one 16 x 2 channel row.
__global__ void ScatterCI8x96x16x2(const void* const* inputs,
                                   void* const* outputs,
                                   U64 channelStride) {
    const auto* src = static_cast<const char2*>(inputs[blockIdx.x]);
    auto* dst = static_cast<char2*>(outputs[blockIdx.x]);
    const unsigned lane = threadIdx.x % kRowWidth;
    for (unsigned channel = threadIdx.x / kRowWidth; channel < 96; channel += kWarpsPerPacket) {
        dst[channel * channelStride + lane] = src[channel * kRowWidth + lane];
    }
}

}  // namespace

cudaError_t LaunchAtaScatterKernel(const void* const* inputs,
                                   void* const* outputs,
                                   U64 numberOfPackets,
                                   const AtaReceiverBlockGeometry& totalShape,
                                   const AtaReceiverBlockGeometry& partialShape,
                                   const std::string& outputType,
                                   cudaStream_t stream) {
    const dim3 threadsPerBlock(256, 1, 1);
    const dim3 blocksPerGrid((numberOfPackets + threadsPerBlock.x - 1) / threadsPerBlock.x, 1, 1);

    if (outputType == "CI8") {
        if (partialShape.numberOfAntennas == 1 && partialShape.numberOfChannels == 96 &&
            partialShape.numberOfSamples == 16 && partialShape.numberOfPolarizations == 2 &&
            totalShape.numberOfPolarizations == 2) {
            ScatterCI8x96x16x2<<<numberOfPackets, kWarpsPerPacket * kRowWidth, 0, stream>>>(
                inputs, outputs, totalShape.numberOfSamples * 2);
            return cudaGetLastError();
        }

        AtaScatterKernel<cuda::std::complex<int8_t>><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
            inputs,
            outputs,
            numberOfPackets,
            totalShape,
            partialShape);
        return cudaGetLastError();
    }

    if (outputType == "CF32") {
        AtaScatterKernel<cuda::std::complex<float>><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
            inputs,
            outputs,
            numberOfPackets,
            totalShape,
            partialShape);
        return cudaGetLastError();
    }

    return cudaErrorNotSupported;
}

}  // namespace Jetstream::Modules
