#pragma once
#define _USE_MATH_DEFINES
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <vector>
#include <complex>
#include <memory>
#include <algorithm>

namespace DSP {

// Simple FFT implementation (Cooley-Tukey radix-2)
class FFT {
public:
    explicit FFT(size_t size, bool optimizeReal = false);
    ~FFT();
    void forward(const float* input, float* magnitudes);
    // Write only [firstBin, endBin) at the corresponding indices of magnitudes.
    void forwardMagnitudes(const float* input, float* magnitudes, size_t firstBin, size_t endBin);
    void forward(const float* input, std::complex<float>* output);
    // input has size_ samples, with positive zero padding if signalLength is smaller.
    // Writes exactly the first size_ / 2 frequency bins to output.
    void forwardPositiveBins(const float* input, std::complex<float>* output, size_t signalLength,
                             bool allowPlatform = true);
    size_t getSize() const { return size_; }

private:
    size_t reversedIndex(size_t i) const {
        return (reversedIndices_[i & lowBitsMask_] << lowBits_) | reversedIndices_[i >> lowBits_];
    }
    size_t lowBitsMask_;
    unsigned lowBits_;
    size_t size_;
    std::vector<std::complex<float>> twiddles_;
    std::vector<std::complex<float>> buffer_;
    std::vector<size_t> reversedIndices_;
    struct PlatformRealTransform;
    std::unique_ptr<PlatformRealTransform> platformReal_;
};

// Biquad filter for lowpass/bandpass
class BiquadFilter {
public:
    BiquadFilter();
    void setLowpass(float frequency, float sampleRate, float Q = 0.707f);
    void setHighpass(float frequency, float sampleRate, float Q = 0.707f);
    void setBandpass(float frequency, float sampleRate, float Q = 2.0f);
    void setHighShelf(float frequency, float sampleRate, float gainDB, float Q = 0.707f);
    float process(float input) {
        const float output = b0_ * input + b1_ * x1_ + b2_ * x2_ - a1_ * y1_ - a2_ * y2_;
        x2_ = x1_;
        x1_ = input;
        y2_ = y1_;
        y1_ = output;
        if (std::abs(y1_) < 1e-20f) y1_ = 0.0f;
        if (std::abs(y2_) < 1e-20f) y2_ = 0.0f;
        return output;
    }
    void reset();

    // Process entire buffer (bidirectional for zero phase)
    void processBuffer(const float* input, float* output, size_t length, bool bidirectional = true);

private:
    float b0_, b1_, b2_;
    float a1_, a2_;
    float x1_, x2_;
    float y1_, y2_;
};

// Linear-phase FIR filter for stable trigger detection
// Uses Kaiser-windowed bandpass design for consistent zero crossings
class FIRFilter {
public:
    FIRFilter();

    // Design Kaiser-windowed bandpass filter centered on frequency
    void designBandpass(float centerFreq, float bandwidth, float sampleRate, float sidelobeAtten = 60.0f);

    // Process single sample
    float process(float input);

    // Get filter delay (for phase compensation)
    size_t getDelay() const { return order_ / 2; }

    // Reset filter state
    void reset();

private:
    std::vector<float> coeffs_;
    std::vector<float> delay_;
    size_t idx_;
    size_t order_;

    // Kaiser window helpers
    static std::vector<float> kaiserWindow(size_t length, float beta);
    static double besselI0(double x);
};

// Pitch detection using autocorrelation
float detectPitch(const float* data, size_t length, float sampleRate, float minFreq = 40.0f, float maxFreq = 2000.0f);

// FFT-based pitch detection (more stable than autocorrelation)
struct PitchDetection {
    float frequency = 0.0f;
    float rms = 0.0f;
    float peakToMeanDb = 0.0f;
    float secondaryFrequency = 0.0f;
    float secondaryToPeakDb = -120.0f;
};

class FFTPitchDetector {
public:
    explicit FFTPitchDetector(size_t size);
    float process(const float* data, size_t length, float sampleRate, float minFreq, float maxFreq);
    PitchDetection processDetailed(const float* data, size_t length, float sampleRate, float minFreq, float maxFreq);
private:
    FFT fft_;
    std::vector<float> window_, windowed_, magnitudes_;
};

float detectPitchFFT(const float* data, size_t length, float sampleRate, float minFreq = 40.0f, float maxFreq = 2000.0f);

// Find zero-crossing trigger point with hysteresis/hold-off (sub-sample precision)
float findTriggerPoint(const float* data, size_t length, int searchStart, int searchEnd);

// Calculate RMS
float calculateRMS(const float* data, size_t length);

} // namespace DSP
