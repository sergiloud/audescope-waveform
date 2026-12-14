#include "waveform.h"
#include <algorithm>
#include <cmath>

namespace Visualizer {

WaveformMultibandAnalyzer::WaveformMultibandAnalyzer()
    : sampleRate_(48000.0f)
    , lowMidCrossoverHz_(MULTIBAND_LOW_MID_CROSSOVER)
    , midHighCrossoverHz_(MULTIBAND_MID_HIGH_CROSSOVER)
    , samplesPerColumn_(1)
    , columnPos_(0)
    , leftMin_(0.0f)
    , leftMax_(0.0f)
    , rightMin_(0.0f)
    , rightMax_(0.0f)
    , leftLowSum_(0.0f)
    , leftMidSum_(0.0f)
    , leftHighSum_(0.0f)
    , rightLowSum_(0.0f)
    , rightMidSum_(0.0f)
    , rightHighSum_(0.0f) {
    splitter_.configure(sampleRate_, lowMidCrossoverHz_, midHighCrossoverHz_);
}

void WaveformMultibandAnalyzer::configure(float sampleRate, size_t samplesPerColumn,
                                          float lowMidCrossoverHz, float midHighCrossoverHz) {
    const float nextSampleRate = std::max(1.0f, sampleRate);
    const size_t nextSamplesPerColumn = std::max<size_t>(1, samplesPerColumn);
    const float nextLowMidCrossoverHz = std::isfinite(lowMidCrossoverHz)
        ? lowMidCrossoverHz : MULTIBAND_LOW_MID_CROSSOVER;
    const float nextMidHighCrossoverHz = std::isfinite(midHighCrossoverHz)
        ? midHighCrossoverHz : MULTIBAND_MID_HIGH_CROSSOVER;

    if (nextSampleRate == sampleRate_ && nextSamplesPerColumn == samplesPerColumn_
        && nextLowMidCrossoverHz == lowMidCrossoverHz_
        && nextMidHighCrossoverHz == midHighCrossoverHz_) {
        return;
    }

    sampleRate_ = nextSampleRate;
    samplesPerColumn_ = nextSamplesPerColumn;
    lowMidCrossoverHz_ = nextLowMidCrossoverHz;
    midHighCrossoverHz_ = nextMidHighCrossoverHz;
    splitter_.configure(sampleRate_, lowMidCrossoverHz_, midHighCrossoverHz_);
    reset();
}

size_t WaveformMultibandAnalyzer::monoSummaryLengthFor(size_t incomingSamples) const {
    const size_t completedColumns = (columnPos_ + incomingSamples) / samplesPerColumn_;
    return completedColumns * WAVEFORM_MONO_SUMMARY_STRIDE;
}

size_t WaveformMultibandAnalyzer::stereoSummaryLengthFor(size_t incomingSamples) const {
    const size_t completedColumns = (columnPos_ + incomingSamples) / samplesPerColumn_;
    return completedColumns * WAVEFORM_STEREO_SUMMARY_STRIDE;
}

const std::vector<float>& WaveformMultibandAnalyzer::processMono(const float* samples, size_t length) {
    summaries_.clear();

    for (size_t i = 0; i < length; i++) {
        const float sample = samples[i];
        const auto bands = hasStereoHistory_ ? splitter_.process(sample, sample) : splitter_.processMono(sample);
        accumulateLeft(sample, bands);

        columnPos_++;
        if (columnPos_ >= samplesPerColumn_) {
            flushMonoColumn();
            resetColumn();
        }
    }

    return summaries_;
}

const std::vector<float>& WaveformMultibandAnalyzer::processMonoStereo(
    const float* left,
    const float* right,
    size_t length
) {
    summaries_.clear();

    for (size_t i = 0; i < length; i++) {
        const float sample = 0.5f * (left[i] + right[i]);
        const auto bands = hasStereoHistory_ ? splitter_.process(sample, sample) : splitter_.processMono(sample);
        accumulateLeft(sample, bands);

        columnPos_++;
        if (columnPos_ >= samplesPerColumn_) {
            flushMonoColumn();
            resetColumn();
        }
    }

    return summaries_;
}

const std::vector<float>& WaveformMultibandAnalyzer::processStereo(
    const float* left,
    const float* right,
    size_t length
) {
    summaries_.clear();

    if (length > 0 && !hasStereoHistory_) {
        // Until the first stereo block, both filters would have received
        // the same samples. Seed the right channel from the live mono history.
        splitter_.copyLeftHistoryToRight();
        hasStereoHistory_ = true;
    }

    for (size_t i = 0; i < length; i++) {
        const MultibandSample bands = splitter_.process(left[i], right[i]);
        accumulateLeft(left[i], bands);
        accumulateRight(right[i], bands);

        columnPos_++;
        if (columnPos_ >= samplesPerColumn_) {
            flushStereoColumn();
            resetColumn();
        }
    }

    return summaries_;
}

void WaveformMultibandAnalyzer::reset() {
    splitter_.reset();
    hasStereoHistory_ = false;
    summaries_.clear();
    resetColumn();
}

void WaveformMultibandAnalyzer::resetColumn() {
    columnPos_ = 0;
    leftMin_ = 0.0f;
    leftMax_ = 0.0f;
    rightMin_ = 0.0f;
    rightMax_ = 0.0f;
    leftLowSum_ = 0.0f;
    leftMidSum_ = 0.0f;
    leftHighSum_ = 0.0f;
    rightLowSum_ = 0.0f;
    rightMidSum_ = 0.0f;
    rightHighSum_ = 0.0f;
}

void WaveformMultibandAnalyzer::accumulateLeft(float sample, const MultibandSample& bands) {
    if (columnPos_ == 0) {
        leftMin_ = sample;
        leftMax_ = sample;
    } else {
        leftMin_ = std::min(leftMin_, sample);
        leftMax_ = std::max(leftMax_, sample);
    }

    leftLowSum_ += bands.lowL * bands.lowL;
    leftMidSum_ += bands.midL * bands.midL;
    leftHighSum_ += bands.highL * bands.highL;
}

void WaveformMultibandAnalyzer::accumulateRight(float sample, const MultibandSample& bands) {
    if (columnPos_ == 0) {
        rightMin_ = sample;
        rightMax_ = sample;
    } else {
        rightMin_ = std::min(rightMin_, sample);
        rightMax_ = std::max(rightMax_, sample);
    }

    rightLowSum_ += bands.lowR * bands.lowR;
    rightMidSum_ += bands.midR * bands.midR;
    rightHighSum_ += bands.highR * bands.highR;
}

void WaveformMultibandAnalyzer::flushMonoColumn() {
    summaries_.push_back(leftMin_);
    summaries_.push_back(leftMax_);
    summaries_.push_back(rms(leftLowSum_));
    summaries_.push_back(rms(leftMidSum_));
    summaries_.push_back(rms(leftHighSum_));
}

void WaveformMultibandAnalyzer::flushStereoColumn() {
    summaries_.push_back(leftMin_);
    summaries_.push_back(leftMax_);
    summaries_.push_back(rms(leftLowSum_));
    summaries_.push_back(rms(leftMidSum_));
    summaries_.push_back(rms(leftHighSum_));
    summaries_.push_back(rightMin_);
    summaries_.push_back(rightMax_);
    summaries_.push_back(rms(rightLowSum_));
    summaries_.push_back(rms(rightMidSum_));
    summaries_.push_back(rms(rightHighSum_));
}

float WaveformMultibandAnalyzer::rms(float sum) const {
    const size_t count = std::max<size_t>(1, columnPos_);
    return std::sqrt(sum / static_cast<float>(count));
}

} // namespace Visualizer
