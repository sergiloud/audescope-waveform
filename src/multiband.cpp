#include "multiband.h"
#include <algorithm>
#include <cmath>

namespace Visualizer {

namespace {
constexpr float MULTIBAND_FILTER_Q = 1.41421356237f;
}

MultibandSplitter::MultibandSplitter()
    : configuredSampleRate_(0.0f)
    , configuredLowMidCrossover_(MULTIBAND_LOW_MID_CROSSOVER)
    , configuredMidHighCrossover_(MULTIBAND_MID_HIGH_CROSSOVER) {
    configure(48000.0f);
}

void MultibandSplitter::configure(float sampleRate, float lowMidCrossoverHz, float midHighCrossoverHz) {
    const float nextSampleRate = std::max(1.0f, sampleRate);
    const float maximum = std::max(0.25f, nextSampleRate * 0.45f);
    const float minimum = std::min(20.0f, maximum * 0.25f);
    const float gap = std::min(MULTIBAND_MIN_CROSSOVER_GAP, (maximum - minimum) * 0.5f);
    const float requestedLow = std::isfinite(lowMidCrossoverHz) ? lowMidCrossoverHz : MULTIBAND_LOW_MID_CROSSOVER;
    const float requestedHigh = std::isfinite(midHighCrossoverHz) ? midHighCrossoverHz : MULTIBAND_MID_HIGH_CROSSOVER;
    const float nextLowMid = std::clamp(requestedLow, minimum, maximum - gap);
    const float nextMidHigh = std::clamp(requestedHigh, nextLowMid + gap, maximum);
    if (nextSampleRate == configuredSampleRate_
        && nextLowMid == configuredLowMidCrossover_
        && nextMidHigh == configuredMidHighCrossover_) {
        return;
    }

    configuredSampleRate_ = nextSampleRate;
    configuredLowMidCrossover_ = nextLowMid;
    configuredMidHighCrossover_ = nextMidHigh;

    lowLpL_.setLowpass(configuredLowMidCrossover_, configuredSampleRate_, MULTIBAND_FILTER_Q);
    lowLpR_.setLowpass(configuredLowMidCrossover_, configuredSampleRate_, MULTIBAND_FILTER_Q);

    midHpL_.setHighpass(configuredLowMidCrossover_, configuredSampleRate_, MULTIBAND_FILTER_Q);
    midHpR_.setHighpass(configuredLowMidCrossover_, configuredSampleRate_, MULTIBAND_FILTER_Q);
    midLpL_.setLowpass(configuredMidHighCrossover_, configuredSampleRate_, MULTIBAND_FILTER_Q);
    midLpR_.setLowpass(configuredMidHighCrossover_, configuredSampleRate_, MULTIBAND_FILTER_Q);

    highHpL_.setHighpass(configuredMidHighCrossover_, configuredSampleRate_, MULTIBAND_FILTER_Q);
    highHpR_.setHighpass(configuredMidHighCrossover_, configuredSampleRate_, MULTIBAND_FILTER_Q);

    reset();
}

MultibandSample MultibandSplitter::process(float left, float right) {
    const float midTmpL = midHpL_.process(left);
    const float midTmpR = midHpR_.process(right);

    return {
        lowLpL_.process(left),
        lowLpR_.process(right),
        midLpL_.process(midTmpL),
        midLpR_.process(midTmpR),
        highHpL_.process(left),
        highHpR_.process(right),
    };
}

MultibandSample MultibandSplitter::processMono(float sample) {
    const float midInput = midHpL_.process(sample);
    const float low = lowLpL_.process(sample);
    const float mid = midLpL_.process(midInput);
    const float high = highHpL_.process(sample);
    return {low, low, mid, mid, high, high};
}

void MultibandSplitter::copyLeftHistoryToRight() {
    lowLpR_ = lowLpL_;
    midHpR_ = midHpL_;
    midLpR_ = midLpL_;
    highHpR_ = highHpL_;
}

void MultibandSplitter::reset() {
    lowLpL_.reset();
    lowLpR_.reset();
    midHpL_.reset();
    midHpR_.reset();
    midLpL_.reset();
    midLpR_.reset();
    highHpL_.reset();
    highHpR_.reset();
}

} // namespace Visualizer
