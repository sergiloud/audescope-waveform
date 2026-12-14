#define _USE_MATH_DEFINES
#include "dsp_utils.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdint>
#if defined(AUDESCOPE_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

namespace DSP {

namespace {
// Inputs checked by the caller cannot overflow. Preserve the operation order
// without the infinity recovery of the general complex multiplication.
inline std::complex<float> boundedProduct(std::complex<float> w, std::complex<float> b) {
    return { w.real() * b.real() - w.imag() * b.imag(),
             w.real() * b.imag() + w.imag() * b.real() };
}

template<bool boundedInput>
void fftButterflies(std::complex<float>* buffer, const std::complex<float>* twiddles, size_t size, size_t firstStage = 2) {
    for (size_t len = firstStage; len <= size; len *= 2) {
        const size_t halfLen = len / 2;
        const auto* stageTwiddles = twiddles + halfLen;
        for (size_t i = 0; i < size; i += len) {
            for (size_t j = 0; j < halfLen; j++) {
                const auto w = stageTwiddles[j];
                const auto b = buffer[i + j + halfLen];
                std::complex<float> t;
                if constexpr (boundedInput) {
                    t = boundedProduct(w, b);
                } else {
                    t = w * b;
                }
                buffer[i + j + halfLen] = buffer[i + j] - t;
                buffer[i + j] = buffer[i + j] + t;
            }
        }
    }
}

void splitButterflies(float* real, float* imag, const std::complex<float>* twiddles, size_t size, size_t firstStage) {
    for (size_t len = firstStage; len <= size; len *= 2) {
        const size_t half = len / 2;
        for (size_t start = 0; start < size; start += len) {
            for (size_t j = 0; j < half; ++j) {
                const size_t even = start + j;
                const size_t odd = even + half;
                const auto rotated = boundedProduct(twiddles[half + j], {real[odd], imag[odd]});
                const float evenReal = real[even];
                const float evenImag = imag[even];
                real[even] = evenReal + rotated.real();
                real[odd] = evenReal - rotated.real();
                imag[even] = evenImag + rotated.imag();
                imag[odd] = evenImag - rotated.imag();
            }
        }
    }
}
}

struct FFT::PlatformRealTransform {
#if defined(AUDESCOPE_USE_ACCELERATE)
    explicit PlatformRealTransform(size_t size) {
        for (auto length = size; length > 1; length >>= 1) ++order;
        setup = vDSP_create_fftsetup(order, FFT_RADIX2);
    }
    ~PlatformRealTransform() {
        if (setup != nullptr) vDSP_destroy_fftsetup(setup);
    }
    vDSP_Length order = 0;
    FFTSetup setup = nullptr;
#endif
};

FFT::FFT(size_t size, bool optimizeReal) : size_(size) {
#if defined(AUDESCOPE_USE_ACCELERATE)
    if (optimizeReal && size >= 512 && (size & (size - 1)) == 0)
        platformReal_ = std::make_unique<PlatformRealTransform>(size);
#else
    (void) optimizeReal;
#endif
    // Store each radix-2 stage contiguously so its inner loop reads linearly.
    // The final stage contains every distinct factor; smaller stages reuse
    // those exact values, including the sign of zero.
    twiddles_.resize(size);
    auto* finalStage = twiddles_.data() + size / 2;
    for (size_t i = 0; i < size / 2; i++) {
        float angle = -2.0f * M_PI * i / size;
        finalStage[i] = std::complex<float>(cosf(angle), sinf(angle));
    }
    for (size_t len = 2; len < size; len *= 2) {
        const size_t halfLen = len / 2;
        for (size_t j = 0; j < halfLen; ++j)
            twiddles_[halfLen + j] = finalStage[j * (size / len)];
    }
    buffer_.resize(size);
    // Reverse each half of the index separately. An N-point permutation needs
    // only 2^ceil(log2(N)/2) entries, which stay in cache across transforms.
    lowBits_ = 0;
    for (size_t span = size_; span >= 4; span >>= 2) ++lowBits_;
    lowBitsMask_ = (size_t{1} << lowBits_) - 1;
    const size_t tableSize = size_ >> lowBits_;
    reversedIndices_.resize(tableSize);
    for (size_t i = 1; i < tableSize; ++i)
        reversedIndices_[i] = (reversedIndices_[i / 2] >> 1) | ((i & 1) * (tableSize / 2));
}

FFT::~FFT() = default;

void FFT::forward(const float* input, std::complex<float>* output) {
    // Most callers own a separate destination. Run the same butterflies there
    // and avoid copying the full transform afterward. Overlapping inputs keep
    // the private workspace so permutation cannot overwrite unread samples.
    const auto inputAddress = reinterpret_cast<std::uintptr_t>(input);
    const auto outputAddress = reinterpret_cast<std::uintptr_t>(output);
    const bool overlaps = outputAddress >= inputAddress
        ? outputAddress - inputAddress < size_ * sizeof(float)
        : inputAddress - outputAddress < size_ * sizeof(std::complex<float>);
    auto* workspace = overlaps ? buffer_.data() : output;
    bool boundedInput = true;
    const float safeMagnitude = std::numeric_limits<float>::max() / (4.0f * size_);
    for (size_t i = 0; i < size_; i++) {
        const float sample = input[reversedIndex(i)];
        boundedInput = boundedInput && std::isfinite(sample) && std::abs(sample) < safeMagnitude;
        workspace[i] = std::complex<float>(sample, 0.0f);
    }
    // Non-finite/extreme input keeps the previous std::complex semantics.
    if (boundedInput) fftButterflies<true>(workspace, twiddles_.data(), size_);
    else fftButterflies<false>(workspace, twiddles_.data(), size_);

    if (overlaps) memcpy(output, buffer_.data(), size_ * sizeof(std::complex<float>));
}

void FFT::forwardPositiveBins(const float* input, std::complex<float>* output, size_t signalLength,
                              bool allowPlatform) {
    const size_t half = size_ / 2;
    const bool quarterPadded = size_ >= 16 && signalLength == size_ / 4;
    const float safeMagnitude = std::numeric_limits<float>::max() / (4.0f * size_);
#if defined(AUDESCOPE_USE_ACCELERATE)
    if (allowPlatform && platformReal_ && platformReal_->setup != nullptr
        && (quarterPadded || signalLength == size_)) {
        // Inspect the IEEE representation even in fast-math builds.
        // Exceptional inputs keep the existing portable complex semantics.
        std::uint32_t maximum;
        std::memcpy(&maximum, &safeMagnitude, sizeof(maximum));
        bool bounded = true;
        for (size_t index = 0; index < signalLength; ++index) {
            std::uint32_t sample;
            std::memcpy(&sample, input + index, sizeof(sample));
            if ((sample & 0x7fffffffu) >= maximum) {
                bounded = false;
                break;
            }
        }
        if (bounded) {
            auto* real = reinterpret_cast<float*>(buffer_.data());
            DSPSplitComplex split { real, real + half };
            vDSP_ctoz(reinterpret_cast<const DSPComplex*>(input), 2, &split, 1, half);
            vDSP_fft_zrip(platformReal_->setup, &split, 1, platformReal_->order, FFT_FORWARD);
            // vDSP's real transform doubles the coefficients and packs
            // Nyquist in imag[0]. Neither changes the analyzer's scale.
            output[0] = {split.realp[0] * 0.5f, 0.0f};
            for (size_t bin = 1; bin < half; ++bin)
                output[bin] = {split.realp[bin] * 0.5f, split.imagp[bin] * 0.5f};
            return;
        }
    }
#else
    (void) allowPlatform;
#endif
    // With 4x zero padding, bit reversal places one signal sample and three
    // positive zeros in each group. The first two radix-2 stages replicate
    // that sample. Only the fourth real lane retains an input negative zero.
    if (quarterPadded) {
        // The complex workspace contains 2N contiguous floats. Keep the two
        // components in separate halves so each butterfly loads consecutive lanes.
        auto* real = reinterpret_cast<float*>(buffer_.data());
        auto* imag = real + size_;
        const auto* twiddles = twiddles_.data();
        bool bounded = true;
        for (size_t i = 0; i < size_; i += 8) {
            const float a = input[reversedIndex(i)];
            const float b = input[reversedIndex(i + 4)];
            if (!(std::abs(a) < safeMagnitude && std::abs(b) < safeMagnitude)) {
                bounded = false;
                break;
            }
            // Fold the length-eight stage into the input permutation.
            for (size_t lane = 0; lane < 4; ++lane) {
                const std::complex<float> even(lane == 3 ? a : a + 0.0f, 0.0f);
                const std::complex<float> odd(lane == 3 ? b : b + 0.0f, 0.0f);
                const auto rotated = boundedProduct(twiddles[4 + lane], odd);
                const auto sum = even + rotated;
                const auto difference = even - rotated;
                real[i + lane] = sum.real();
                imag[i + lane] = sum.imag();
                real[i + 4 + lane] = difference.real();
                imag[i + 4 + lane] = difference.imag();
            }
        }
        if (bounded) {
            // Complete independent 8 KiB tiles before traversing the full workspace.
            const size_t tile = std::min<size_t>(1024, half);
            for (size_t block = 0; block < size_; block += tile)
                splitButterflies(real + block, imag + block, twiddles, tile, 16);
            splitButterflies(real, imag, twiddles, half, tile * 2);
            splitButterflies(real + half, imag + half, twiddles, half, tile * 2);
            // Only the sums from the last stage are positive-frequency bins.
            for (size_t bin = 0; bin < half; ++bin) {
                const size_t odd = half + bin;
                output[bin] = std::complex<float>(real[bin], imag[bin])
                    + boundedProduct(twiddles[odd], {real[odd], imag[odd]});
            }
            return;
        }
    }
    forward(input, buffer_.data());
    std::copy_n(buffer_.data(), size_ / 2, output);
}

void FFT::forward(const float* input, float* magnitudes) {
    forwardMagnitudes(input, magnitudes, 0, size_ / 2);
}

void FFT::forwardMagnitudes(const float* input, float* magnitudes, size_t firstBin, size_t endBin) {
    // The complex transform and overlap fallback can share one workspace.
    forward(input, buffer_.data());

    // Calculate magnitudes (only first half is useful)
    // Scale by 2/N for correct magnitude
    float scale = 2.0f / size_;
    for (size_t i = firstBin; i < std::min(endBin, size_ / 2); i++) {
        magnitudes[i] = std::abs(buffer_[i]) * scale;
    }
}

// BiquadFilter Implementation
BiquadFilter::BiquadFilter()
    : b0_(1), b1_(0), b2_(0), a1_(0), a2_(0)
    , x1_(0), x2_(0), y1_(0), y2_(0) {}

void BiquadFilter::setLowpass(float frequency, float sampleRate, float Q) {
    float omega = 2.0f * M_PI * frequency / sampleRate;
    float sinOmega = sinf(omega);
    float cosOmega = cosf(omega);
    float alpha = sinOmega / (2.0f * Q);

    float a0 = 1.0f + alpha;
    b0_ = (1.0f - cosOmega) / 2.0f / a0;
    b1_ = (1.0f - cosOmega) / a0;
    b2_ = (1.0f - cosOmega) / 2.0f / a0;
    a1_ = -2.0f * cosOmega / a0;
    a2_ = (1.0f - alpha) / a0;
}

void BiquadFilter::setHighpass(float frequency, float sampleRate, float Q) {
    float omega = 2.0f * M_PI * frequency / sampleRate;
    float sinOmega = sinf(omega);
    float cosOmega = cosf(omega);
    float alpha = sinOmega / (2.0f * Q);

    float a0 = 1.0f + alpha;
    b0_ = (1.0f + cosOmega) / 2.0f / a0;
    b1_ = -(1.0f + cosOmega) / a0;
    b2_ = (1.0f + cosOmega) / 2.0f / a0;
    a1_ = -2.0f * cosOmega / a0;
    a2_ = (1.0f - alpha) / a0;
}

void BiquadFilter::setBandpass(float frequency, float sampleRate, float Q) {
    float omega = 2.0f * M_PI * frequency / sampleRate;
    float sinOmega = sinf(omega);
    float cosOmega = cosf(omega);
    float alpha = sinOmega / (2.0f * Q);

    float a0 = 1.0f + alpha;
    b0_ = alpha / a0;
    b1_ = 0.0f;
    b2_ = -alpha / a0;
    a1_ = -2.0f * cosOmega / a0;
    a2_ = (1.0f - alpha) / a0;
}

void BiquadFilter::setHighShelf(float frequency, float sampleRate, float gainDB, float Q) {
    float A = powf(10.0f, gainDB / 40.0f);  // sqrt(10^(dB/20))
    float omega = 2.0f * M_PI * frequency / sampleRate;
    float sinOmega = sinf(omega);
    float cosOmega = cosf(omega);
    float alpha = sinOmega / (2.0f * Q);

    float a0 = (A + 1.0f) - (A - 1.0f) * cosOmega + 2.0f * sqrtf(A) * alpha;
    b0_ = A * ((A + 1.0f) + (A - 1.0f) * cosOmega + 2.0f * sqrtf(A) * alpha) / a0;
    b1_ = -2.0f * A * ((A - 1.0f) + (A + 1.0f) * cosOmega) / a0;
    b2_ = A * ((A + 1.0f) + (A - 1.0f) * cosOmega - 2.0f * sqrtf(A) * alpha) / a0;
    a1_ = 2.0f * ((A - 1.0f) - (A + 1.0f) * cosOmega) / a0;
    a2_ = ((A + 1.0f) - (A - 1.0f) * cosOmega - 2.0f * sqrtf(A) * alpha) / a0;
}

void BiquadFilter::reset() {
    x1_ = x2_ = y1_ = y2_ = 0.0f;
}

void BiquadFilter::processBuffer(const float* input, float* output, size_t length, bool bidirectional) {
    reset();

    // Forward pass
    for (size_t i = 0; i < length; i++) {
        output[i] = process(input[i]);
    }

    if (bidirectional) {
        // Backward pass for zero phase delay
        reset();
        for (int i = length - 1; i >= 0; i--) {
            output[i] = process(output[i]);
        }
    }
}

// FIRFilter Implementation
FIRFilter::FIRFilter() : idx_(0), order_(0) {}

// Modified Bessel function of the first kind, order 0 (I0)
// Approximation from Abramowitz and Stegun
double FIRFilter::besselI0(double x) {
    double ax = std::abs(x);
    if (ax <= 3.75) {
        double y = (x / 3.75);
        y *= y;
        return 1.0 + y * (3.5156229 + y * (3.0899424 + y * (1.2067492 +
               y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))));
    } else {
        double y = 3.75 / ax;
        return (std::exp(ax) / std::sqrt(ax)) * (0.39894228 +
               y * (0.01328592 + y * (0.00225319 + y * (-0.00157565 +
               y * (0.00916281 + y * (-0.02057706 + y * (0.02635537 +
               y * (-0.01647633 + y * 0.00392377))))))));
    }
}

std::vector<float> FIRFilter::kaiserWindow(size_t length, float beta) {
    std::vector<float> window(length);
    if (length == 0) return window;
    const double denom = besselI0(static_cast<double>(beta));
    const double M = static_cast<double>(length - 1);
    for (size_t n = 0; n < length; ++n) {
        double ratio = (M == 0.0) ? 0.0 : (2.0 * static_cast<double>(n) / M - 1.0);
        double val = besselI0(static_cast<double>(beta) *
                    std::sqrt(std::max(0.0, 1.0 - ratio * ratio))) / denom;
        window[n] = static_cast<float>(val);
    }
    return window;
}

void FIRFilter::designBandpass(float centerFreq, float bandwidth, float sampleRate, float sidelobeAtten) {
    // Kaiser beta from sidelobe attenuation
    float beta = sidelobeAtten < 21.0f ? 0.0f
               : sidelobeAtten < 50.0f ? 0.5842f * powf(sidelobeAtten - 21.0f, 0.4f) +
                                         0.07886f * (sidelobeAtten - 21.0f)
               : 0.1102f * (sidelobeAtten - 8.7f);

    // Normalized frequencies
    float wc1 = 2.0f * static_cast<float>(M_PI) * (centerFreq - bandwidth / 2.0f) / sampleRate;
    float wc2 = 2.0f * static_cast<float>(M_PI) * (centerFreq + bandwidth / 2.0f) / sampleRate;
    wc1 = std::max(wc1, 0.001f);
    wc2 = std::min(wc2, static_cast<float>(M_PI) - 0.001f);

    // Calculate filter order
    float deltaF = (wc2 - wc1) / static_cast<float>(M_PI);
    int order = static_cast<int>((sidelobeAtten - 8) / (2.285 * deltaF * M_PI));
    order = std::clamp(order, 1, 512);
    order_ = static_cast<size_t>(order);

    size_t len = order + 1;
    size_t centerTap = len / 2;

    // Ideal bandpass impulse response
    std::vector<float> ideal(len);
    for (size_t i = 0; i < len; ++i) {
        if (i == centerTap) {
            ideal[i] = (wc2 - wc1) / static_cast<float>(M_PI);
        } else {
            float n = static_cast<float>(static_cast<int>(i) - static_cast<int>(centerTap));
            ideal[i] = (sinf(wc2 * n) - sinf(wc1 * n)) / (static_cast<float>(M_PI) * n);
        }
    }

    // Apply Kaiser window
    std::vector<float> window = kaiserWindow(len, beta);
    coeffs_.resize(len);
    for (size_t i = 0; i < len; ++i) {
        coeffs_[i] = ideal[i] * window[i];
    }

    // Normalize to unity gain at center frequency
    float centerOmega = 2.0f * static_cast<float>(M_PI) * centerFreq / sampleRate;
    float response = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        response += coeffs_[i] * cosf(centerOmega *
                   (static_cast<float>(i) - static_cast<float>(centerTap)));
    }
    if (std::abs(response) > 1e-6f) {
        float scale = 1.0f / response;
        for (float& coeff : coeffs_) {
            coeff *= scale;
        }
    }

    // Reset delay line
    // Keep a mirrored ring so each FIR window is contiguous, even across wraparound.
    delay_.assign(len * 2, 0.0f);
    idx_ = 0;
}

float FIRFilter::process(float input) {
    if (coeffs_.empty()) return input;

    size_t nTaps = coeffs_.size();
    delay_[idx_] = input;
    delay_[idx_ + nTaps] = input;
    const float* window = delay_.data() + idx_;

    // Accumulate independent lanes so the compiler can use vector operations
    // without enabling fast math for the rest of the audio engine.
    constexpr size_t lanes = 4;
    float sums[lanes] {};
    float remainder = 0.0f;
    size_t tap = 0;

    if (nTaps % 2 == 1) {
        const size_t centerTap = nTaps / 2;
        remainder = coeffs_[centerTap] * window[centerTap];
        for (; tap + lanes <= centerTap; tap += lanes) {
            for (size_t lane = 0; lane < lanes; ++lane) {
                const size_t i = tap + lane;
                sums[lane] += coeffs_[i] * (window[i] + window[nTaps - 1 - i]);
            }
        }
        for (; tap < centerTap; ++tap) {
            remainder += coeffs_[tap] * (window[tap] + window[nTaps - 1 - tap]);
        }
    } else {
        // Even tap designs are not symmetric around an integer sample here.
        for (; tap + lanes <= nTaps; tap += lanes) {
            for (size_t lane = 0; lane < lanes; ++lane) {
                sums[lane] += coeffs_[tap + lane] * window[tap + lane];
            }
        }
        for (; tap < nTaps; ++tap) {
            remainder += coeffs_[tap] * window[tap];
        }
    }

    const float out = (sums[0] + sums[1]) + (sums[2] + sums[3]) + remainder;

    if (++idx_ == nTaps) idx_ = 0;
    return out;
}

void FIRFilter::reset() {
    std::fill(delay_.begin(), delay_.end(), 0.0f);
    idx_ = 0;
}

// Pitch detection using autocorrelation
float detectPitch(const float* data, size_t length, float sampleRate, float minFreq, float maxFreq) {
    int minPeriod = static_cast<int>(sampleRate / maxFreq);
    int maxPeriod = static_cast<int>(sampleRate / minFreq);

    maxPeriod = std::min(maxPeriod, static_cast<int>(length / 2));
    if (maxPeriod <= minPeriod) return 0.0f;

    float bestCorrelation = -1.0f;
    int bestPeriod = 0;

    // Use a simplified autocorrelation: only compute for lags in range
    for (int period = minPeriod; period < maxPeriod; period++) {
        float correlation = 0.0f;
        float energy1 = 0.0f;
        float energy2 = 0.0f;

        // Use fewer samples for performance, but enough for accuracy
        int samples = std::min(static_cast<int>(length) - period, 512); 
        
        for (int i = 0; i < samples; i++) {
            correlation += data[i] * data[i + period];
            energy1 += data[i] * data[i];
            energy2 += data[i + period] * data[i + period];
        }

        // Normalized correlation
        if (energy1 > 1e-9f && energy2 > 1e-9f) {
            float norm = sqrtf(energy1 * energy2);
            correlation /= norm;
            
            if (correlation > bestCorrelation) {
                bestCorrelation = correlation;
                bestPeriod = period;
            }
        }
    }
    
    // Threshold for valid pitch
    if (bestCorrelation < 0.5f || bestPeriod == 0) {
        return 0.0f; // No confident pitch found
    }

    // Parabolic interpolation for sub-sample accuracy could be added here
    // but basic integer period is often enough for visual stabilization

    return sampleRate / bestPeriod;
}

// FFT-based pitch detection (more stable than autocorrelation)
float detectPitchFFT(const float* data, size_t length, float sampleRate, float minFreq, float maxFreq) {
    // Use power-of-2 FFT size
    size_t fftSize = 2048;
    if (length < fftSize) {
        fftSize = 1024;
        if (length < fftSize) {
            fftSize = 512;
        }
    }

    FFTPitchDetector detector(fftSize);
    return detector.process(data, length, sampleRate, minFreq, maxFreq);
}

FFTPitchDetector::FFTPitchDetector(size_t size)
    : fft_(size), window_(size), windowed_(size), magnitudes_(size / 2) {
    for (size_t i = 0; i < size; ++i)
        window_[i] = 0.5f * (1.0f - cosf(2.0f * static_cast<float>(M_PI) * i / size));
}

float FFTPitchDetector::process(const float* data, size_t length, float sampleRate, float minFreq, float maxFreq) {
    return processDetailed(data, length, sampleRate, minFreq, maxFreq).frequency;
}

PitchDetection FFTPitchDetector::processDetailed(const float* data, size_t length, float sampleRate, float minFreq, float maxFreq) {
    PitchDetection result;
    if (data == nullptr || length == 0 || !std::isfinite(sampleRate) || sampleRate <= 0.0f) return result;

    const size_t fftSize = fft_.getSize();
    auto& magnitudes = magnitudes_;

    // Apply Hann window and run FFT
    size_t copyLen = std::min(length, fftSize);
    double sumSquares = 0.0;
    for (size_t i = 0; i < copyLen; i++) {
        sumSquares += static_cast<double>(data[i]) * data[i];
        windowed_[i] = data[i] * window_[i];
    }
    result.rms = static_cast<float>(std::sqrt(sumSquares / static_cast<double>(copyLen)));
    // Every represented input sample is zero: the transform and peak search
    // would return this same empty detection. Do not threshold quiet audio.
    if (sumSquares == 0.0) return result;
    std::fill(windowed_.begin() + copyLen, windowed_.end(), 0.0f);

    // Find peak in frequency range
    int minBin = std::max(1, static_cast<int>(minFreq * fftSize / sampleRate));
    int maxBin = std::min(static_cast<int>(fftSize / 2 - 1), static_cast<int>(maxFreq * fftSize / sampleRate));

    if (minBin >= maxBin) {
        return result;
    }

    // One neighbour on either side is needed for sub-bin peak interpolation.
    fft_.forwardMagnitudes(windowed_.data(), magnitudes.data(), minBin - 1, maxBin + 2);
    float peakMag = 0.0f;
    int peakBin = minBin;
    for (int i = minBin; i <= maxBin; i++) {
        if (magnitudes[i] > peakMag) {
            peakMag = magnitudes[i];
            peakBin = i;
        }
    }

    // Compare the strongest bin with the mean of other bins in the search band.
    // Broadband noise can contain a tall random FFT peak, but it rarely keeps
    // both strong contrast and a stable frequency across consecutive frames.
    double noiseSum = 0.0;
    size_t noiseCount = 0;
    int secondaryPeakBin = -1;
    float secondaryPeakMag = 0.0f;
    for (int i = minBin; i <= maxBin; ++i) {
        if (std::abs(i - peakBin) <= 2) continue;
        const float magnitude = magnitudes[static_cast<size_t>(i)];
        noiseSum += magnitude;
        ++noiseCount;
        if (magnitude > secondaryPeakMag) {
            secondaryPeakMag = magnitude;
            secondaryPeakBin = i;
        }
    }
    const float meanNoise = noiseCount > 0 ? static_cast<float>(noiseSum / noiseCount) : 0.0f;
    if (peakMag > 1e-9f && meanNoise > 1e-12f) {
        result.peakToMeanDb = 20.0f * std::log10(peakMag / meanNoise);
    }
    if (peakMag > 1e-9f && secondaryPeakBin > 0) {
        float secondaryOffset = 0.0f;
        if (secondaryPeakBin < static_cast<int>(fftSize / 2) - 1) {
            const float a = magnitudes[static_cast<size_t>(secondaryPeakBin - 1)];
            const float b = magnitudes[static_cast<size_t>(secondaryPeakBin)];
            const float c = magnitudes[static_cast<size_t>(secondaryPeakBin + 1)];
            const float denominator = a - 2.0f * b + c;
            if (std::abs(denominator) > 1e-9f)
                secondaryOffset = std::clamp(0.5f * (a - c) / denominator, -0.5f, 0.5f);
        }
        result.secondaryFrequency = (static_cast<float>(secondaryPeakBin) + secondaryOffset)
            * sampleRate / static_cast<float>(fftSize);
        result.secondaryToPeakDb = 20.0f * std::log10(std::max(secondaryPeakMag, 1e-12f) / peakMag);
    }

    if (peakMag < 1e-6f) return result;

    // Quadratic interpolation for sub-bin accuracy
    float offset = 0.0f;
    if (peakBin > 0 && peakBin < static_cast<int>(fftSize / 2) - 1) {
        const float y1 = magnitudes[peakBin - 1];
        const float y2 = magnitudes[peakBin];
        const float y3 = magnitudes[peakBin + 1];
        float denom = y1 - 2.0f * y2 + y3;
        if (std::abs(denom) > 1e-9f) {
            offset = 0.5f * (y1 - y3) / denom;
            offset = std::clamp(offset, -0.5f, 0.5f);
        }
    }

    result.frequency = (static_cast<float>(peakBin) + offset) * sampleRate / static_cast<float>(fftSize);
    return result;
}

// Find zero-crossing trigger point (sub-sample precision)
// searches in [searchStart, searchEnd)
// Finds the STRONGEST (steepest slope) rising zero crossing for consistency
float findTriggerPoint(const float* data, size_t length, int searchStart, int searchEnd) {
    searchStart = std::max(1, searchStart); // Need i-1
    searchEnd = std::min(static_cast<int>(length), searchEnd);

    if (searchStart >= searchEnd) return -1.0f;

    // Find the zero crossing with the steepest positive slope
    float bestSlope = 0.0f;
    int bestIdx = -1;

    for (int i = searchStart; i < searchEnd; i++) {
        float prev = data[i - 1];
        float curr = data[i];

        // Rising zero crossing: prev < 0 and curr >= 0
        if (prev < 0.0f && curr >= 0.0f) {
            float slope = curr - prev; // Always positive for rising crossing
            if (slope > bestSlope) {
                bestSlope = slope;
                bestIdx = i;
            }
        }
    }

    if (bestIdx < 0) return -1.0f;

    // Linear interpolation for sub-sample precision
    float prev = data[bestIdx - 1];
    float curr = data[bestIdx];
    float t = -prev / (curr - prev);
    return static_cast<float>(bestIdx - 1) + t;
}

// Calculate RMS
float calculateRMS(const float* data, size_t length) {
    if (length == 0) return 0.0f;
    float sum = 0.0f;
    for (size_t i = 0; i < length; i++) {
        sum += data[i] * data[i];
    }
    return sqrtf(sum / length);
}

} // namespace DSP
