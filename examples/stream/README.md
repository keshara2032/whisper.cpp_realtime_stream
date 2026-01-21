# whisper.cpp/examples/stream

This is a naive example of performing real-time inference on audio from your microphone.
The `whisper-stream` tool samples the audio every half a second and runs the transcription continously.
More info is available in [issue #10](https://github.com/ggerganov/whisper.cpp/issues/10).

```bash
./build/bin/whisper-stream -m ./models/ggml-base.en.bin -t 8 --step 500 --length 5000
```

https://user-images.githubusercontent.com/1991296/194935793-76afede7-cfa8-48d8-a80f-28ba83be7d09.mp4

## Sliding window mode with VAD

Setting the `--step` argument to `0` enables the sliding window mode:

```bash
 ./build/bin/whisper-stream -m ./models/ggml-base.en.bin -t 6 --step 0 --length 30000 -vth 0.6
```

In this mode, the tool will transcribe only after some speech activity is detected. A very
basic VAD detector is used, but in theory a more sophisticated approach can be added. The
`-vth` argument determines the VAD threshold - higher values will make it detect silence more often.
It's best to tune it to the specific use case, but a value around `0.6` should be OK in general.
When silence is detected, it will transcribe the last `--length` milliseconds of audio and output
a transcription block that is suitable for parsing.

## Building

The `whisper-stream` tool depends on SDL2 library to capture audio from the microphone. You can build it like this:

```bash
# Install SDL2
# On Debian based linux distributions:
sudo apt-get install libsdl2-dev

# On Fedora Linux:
sudo dnf install SDL2 SDL2-devel

# Install SDL2 on Mac OS
brew install sdl2

cmake -B build -DWHISPER_SDL2=ON
cmake --build build --config Release

./build/bin/whisper-stream
```

## Web version

This tool can also run in the browser: [examples/stream.wasm](/examples/stream.wasm)

## FIFO-based streaming (egosim_stream)

For scenarios where audio and transcripts are exchanged through named pipes:

1. Create the pipes (once per boot/session):
   ```bash
   mkfifo /tmp/whisper.pcm /tmp/egosim_transcript.fifo
   ```
2. Start the microphone feeder (writes raw PCM to the audio FIFO):
   ```bash
   python examples/stream/fifo_mic_writer.py --fifo /tmp/whisper.pcm
   ```
3. Launch the Whisper loop that reads audio FIFO and writes transcripts to the other FIFO:
   ```bash
   ./build/bin/egosim_stream \
     --model models/ggml-base.en.bin \
     --fifo /tmp/whisper.pcm \
     --text-fifo /tmp/egosim_transcript.fifo \
     --step 1500
   ```
4. (Optional) Watch transcripts in real time via the helper script:
   ```bash
   python examples/stream/fifo_transcript_reader.py /tmp/egosim_transcript.fifo --timestamp
   ```

Order matters: the reader can attach at any time, but the microphone writer should be running before `egosim_stream` starts consuming audio. Use matching FIFO paths if you customize them via flags or by editing `egosim_stream.cpp`.
