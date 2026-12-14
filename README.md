# AudeScope Waveform Engine

A standalone source extract of the native waveform analyzer used by AudeScope, an Audesign fork of Prism. This is the waveform library, not the AudeScope desktop app, installers, or AU/VST3 plugins.

It consumes blocks of floating-point PCM and returns display columns. Each channel's column is laid out as `[min, max, lowRms, midRms, highRms]`. Mono uses five floats; stereo uses ten, left then right. An incomplete column carries forward to the next call. By default the crossover points are 250 Hz and 2.5 kHz; both are configurable.

```cpp
#include "waveform.h"

Visualizer::WaveformMultibandAnalyzer meter;
meter.configure(48000.0f, 480); // One display column per 10 ms.
const auto& columns = meter.processStereo(left, right, frameCount);
// Consume or copy columns before calling a processing method again.
```

Use one analyzer per stream. For stereo both channel buffers must contain at least `frameCount` samples. If you supply audio callbacks, provide your own threading and real-time allocation strategy before using this in a plug-in callback; the interface uses an internal vector. No audio capture, playback, recording, host integration or sound files are needed.

## Build and test

With a C++17 compiler and CMake 3.16+:

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Without CMake, using a POSIX shell and C++17 compiler:

```sh
c++ -std=c++17 -O2 -Isrc src/waveform.cpp src/multiband.cpp src/dsp_utils.cpp \
  tests/waveform_test.cpp -o waveform-test
for test in chunking bands stereo; do ./waveform-test "$test" || exit; done
```

The tests use generated signals only: block-boundary invariance, low/mid/high band response at 44.1, 48 and 96 kHz, and independent stereo peak and RMS summaries. The direct C++17 build and all three checks passed on Linux; the CMake path and Apple platform builds were not run.

## License and provenance

The six C++ source files under `src/` are preserved source files from AudeScope's `apps/audescope/native/src`. The extraction adds the build target, documentation and synthetic tests; it does not modify those six originals. See [LICENSE](LICENSE), [NOTICE](NOTICE), the [original AudeScope notice](NOTICE.upstream), and [third-party notices](THIRD_PARTY_NOTICES.md).

This module is newly published. It is not the complete corresponding-source archive for the AudeScope binaries.
