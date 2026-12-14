// SPDX-License-Identifier: GPL-3.0-only
#include "waveform.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Visualizer::WaveformMultibandAnalyzer;
using Samples = std::vector<float>;
void check(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}
Samples tone(int rate, int hz, float gain) {
    Samples x(rate / 2);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = gain * std::sin(6.283185307179586 * hz * i / rate);
    return x;
}
void chunking() {
    Samples x{-1.f, .5f, .125f, -.75f, .25f, -.25f, 0.f, .5f, 0.75f};
    WaveformMultibandAnalyzer a, b;
    a.configure(48000.f, 4); b.configure(48000.f, 4);
    const auto whole = a.processMono(x.data(), x.size());
    Samples blocked;
    size_t start = 0;
    for (size_t count : {size_t{3}, size_t{2}, size_t{4}}) {
        const auto& next = b.processMono(x.data() + start, count);
        blocked.insert(blocked.end(), next.begin(), next.end());
        start += count;
    }
    check(whole == blocked, "The summary must not depend on block size");
    check(whole.size() == 10 && whole[0] == -1.f && whole[1] == .5f,
          "The first column must contain the expected extrema");
    check(b.pendingColumnSamples() == 1, "Keep the incomplete column");
    b.reset();
    check(b.pendingColumnSamples() == 0, "Reset clears the pending column");
}
void bands() {
    for (int rate : {44100, 48000, 96000}) {
        int expected = 0;
        for (int hz : {80, 1000, 8000}) {
            const auto x = tone(rate, hz, .5f);
            WaveformMultibandAnalyzer a;
            a.configure(rate, rate / 100);
            auto y = a.processMono(x.data(), x.size());
            check(y.size() >= 5 && y.size() % 5 == 0, "Invalid mono column layout");
            const auto band = y.end() - 3;
            check(std::max_element(band, y.end()) - band == expected++,
                  "Unexpected dominant waveform band");
        }
    }
}
void stereo() {
    const auto l = tone(48000, 80, .8f);
    const auto r = tone(48000, 8000, .2f);
    WaveformMultibandAnalyzer a;
    a.configure(48000.f, 480);
    auto y = a.processStereo(l.data(), r.data(), l.size());
    check(y.size() >= 10 && y.size() % 10 == 0, "Invalid stereo column layout");
    const auto n = y.size() - 10;
    check(y[n] < -.7f && y[n+1] > .7f, "Left channel extrema were lost");
    check(y[n+5] > -.21f && y[n+6] < .21f, "Left channel leaked into right");
    check(y[n+2] > y[n+4] && y[n+9] > y[n+7], "Channel bands not independent");
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) return 2;
        std::string mode = argv[1];
        if (mode == "chunking") chunking();
        else if (mode == "bands") bands();
        else if (mode == "stereo") stereo();
        else return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
    return 0;
}
