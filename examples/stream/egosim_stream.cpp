// Real-time speech recognition of input from a microphone
//
// A very quick-n-dirty implementation serving mainly as a proof of concept.
//
#include "common-sdl.h"
#include "common.h"
#include "common-whisper.h"
#include "whisper.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

static const char * kDefaultTranscriptFifoPath = "/tmp/egosim_transcript.fifo";

// command-line parameters
struct whisper_params {
    int32_t n_threads  = std::min(4, (int32_t) std::thread::hardware_concurrency());
    int32_t step_ms    = 3000;
    int32_t length_ms  = 10000;
    int32_t keep_ms    = 200;
    int32_t capture_id = -1;
    int32_t max_tokens = 32;
    int32_t audio_ctx  = 0;
    int32_t beam_size  = -1;

    float vad_thold    = 0.6f;
    float freq_thold   = 100.0f;

    bool translate     = false;
    bool no_fallback   = false;
    bool print_special = false;
    bool no_context    = true;
    bool no_timestamps = false;
    bool tinydiarize   = false;
    bool save_audio    = false; // save audio to wav file
    bool use_gpu       = true;
    bool flash_attn    = true;

    std::string language  = "en";
    std::string model     = "models/ggml-base.en.bin";
    std::string fname_out;
    std::string fifo_path;
    std::string text_fifo_path = kDefaultTranscriptFifoPath;
};

void whisper_print_usage(int argc, char ** argv, const whisper_params & params);

static bool whisper_params_parse(int argc, char ** argv, whisper_params & params) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            whisper_print_usage(argc, argv, params);
            exit(0);
        }
        else if (arg == "-t"    || arg == "--threads")       { params.n_threads     = std::stoi(argv[++i]); }
        else if (                  arg == "--step")          { params.step_ms       = std::stoi(argv[++i]); }
        else if (                  arg == "--length")        { params.length_ms     = std::stoi(argv[++i]); }
        else if (                  arg == "--keep")          { params.keep_ms       = std::stoi(argv[++i]); }
        else if (arg == "-c"    || arg == "--capture")       { params.capture_id    = std::stoi(argv[++i]); }
        else if (arg == "-mt"   || arg == "--max-tokens")    { params.max_tokens    = std::stoi(argv[++i]); }
        else if (arg == "-ac"   || arg == "--audio-ctx")     { params.audio_ctx     = std::stoi(argv[++i]); }
        else if (arg == "-bs"   || arg == "--beam-size")     { params.beam_size     = std::stoi(argv[++i]); }
        else if (arg == "-vth"  || arg == "--vad-thold")     { params.vad_thold     = std::stof(argv[++i]); }
        else if (arg == "-fth"  || arg == "--freq-thold")    { params.freq_thold    = std::stof(argv[++i]); }
        else if (arg == "-tr"   || arg == "--translate")     { params.translate     = true; }
        else if (arg == "-nf"   || arg == "--no-fallback")   { params.no_fallback   = true; }
        else if (arg == "-ps"   || arg == "--print-special") { params.print_special = true; }
        else if (arg == "-kc"   || arg == "--keep-context")  { params.no_context    = false; }
        else if (arg == "-l"    || arg == "--language")      { params.language      = argv[++i]; }
        else if (arg == "-m"    || arg == "--model")         { params.model         = argv[++i]; }
        else if (arg == "-f"    || arg == "--file")          { params.fname_out     = argv[++i]; }
        else if (                  arg == "--fifo")          { params.fifo_path     = argv[++i]; }
        else if (                  arg == "--text-fifo")     { params.text_fifo_path= argv[++i]; }
        else if (arg == "-tdrz" || arg == "--tinydiarize")   { params.tinydiarize   = true; }
        else if (arg == "-sa"   || arg == "--save-audio")    { params.save_audio    = true; }
        else if (arg == "-ng"   || arg == "--no-gpu")        { params.use_gpu       = false; }
        else if (arg == "-fa"   || arg == "--flash-attn")    { params.flash_attn    = true; }
        else if (arg == "-nfa"  || arg == "--no-flash-attn") { params.flash_attn    = false; }

        else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            whisper_print_usage(argc, argv, params);
            exit(0);
        }
    }

    return true;
}

void whisper_print_usage(int /*argc*/, char ** argv, const whisper_params & params) {
    fprintf(stderr, "\n");
    fprintf(stderr, "usage: %s [options]\n", argv[0]);
    fprintf(stderr, "\n");
    fprintf(stderr, "options:\n");
    fprintf(stderr, "  -h,       --help          [default] show this help message and exit\n");
    fprintf(stderr, "  -t N,     --threads N     [%-7d] number of threads to use during computation\n",    params.n_threads);
    fprintf(stderr, "            --step N        [%-7d] audio step size in milliseconds\n",                params.step_ms);
    fprintf(stderr, "            --length N      [%-7d] audio length in milliseconds\n",                   params.length_ms);
    fprintf(stderr, "            --keep N        [%-7d] audio to keep from previous step in ms\n",         params.keep_ms);
    fprintf(stderr, "  -c ID,    --capture ID    [%-7d] capture device ID\n",                              params.capture_id);
    fprintf(stderr, "  -mt N,    --max-tokens N  [%-7d] maximum number of tokens per audio chunk\n",       params.max_tokens);
    fprintf(stderr, "  -ac N,    --audio-ctx N   [%-7d] audio context size (0 - all)\n",                   params.audio_ctx);
    fprintf(stderr, "  -bs N,    --beam-size N   [%-7d] beam size for beam search\n",                      params.beam_size);
    fprintf(stderr, "  -vth N,   --vad-thold N   [%-7.2f] voice activity detection threshold\n",           params.vad_thold);
    fprintf(stderr, "  -fth N,   --freq-thold N  [%-7.2f] high-pass frequency cutoff\n",                   params.freq_thold);
    fprintf(stderr, "  -tr,      --translate     [%-7s] translate from source language to english\n",      params.translate ? "true" : "false");
    fprintf(stderr, "  -nf,      --no-fallback   [%-7s] do not use temperature fallback while decoding\n", params.no_fallback ? "true" : "false");
    fprintf(stderr, "  -ps,      --print-special [%-7s] print special tokens\n",                           params.print_special ? "true" : "false");
    fprintf(stderr, "  -kc,      --keep-context  [%-7s] keep context between audio chunks\n",              params.no_context ? "false" : "true");
    fprintf(stderr, "  -l LANG,  --language LANG [%-7s] spoken language\n",                                params.language.c_str());
    fprintf(stderr, "  -m FNAME, --model FNAME   [%-7s] model path\n",                                     params.model.c_str());
    fprintf(stderr, "  -f FNAME, --file FNAME    [%-7s] text output file name\n",                          params.fname_out.c_str());
    fprintf(stderr, "            --fifo PATH    [%-7s] read 16-bit PCM audio from FIFO pipe\n",           params.fifo_path.empty() ? "none" : params.fifo_path.c_str());
    fprintf(stderr, "            --text-fifo PATH [%-7s] write transcripts to FIFO (default %s)\n",
            params.text_fifo_path.empty() ? "none" : params.text_fifo_path.c_str(), kDefaultTranscriptFifoPath);
    fprintf(stderr, "  -tdrz,    --tinydiarize   [%-7s] enable tinydiarize (requires a tdrz model)\n",     params.tinydiarize ? "true" : "false");
    fprintf(stderr, "  -sa,      --save-audio    [%-7s] save the recorded audio to a file\n",              params.save_audio ? "true" : "false");
    fprintf(stderr, "  -ng,      --no-gpu        [%-7s] disable GPU inference\n",                          params.use_gpu ? "false" : "true");
    fprintf(stderr, "  -fa,      --flash-attn    [%-7s] enable flash attention during inference\n",        params.flash_attn ? "true" : "false");
    fprintf(stderr, "  -nfa,     --no-flash-attn [%-7s] disable flash attention during inference\n",       params.flash_attn ? "false" : "true");
    fprintf(stderr, "\n");
}

static int open_fifo_reader(const std::string & path) {
#ifdef _WIN32
    (void) path;
    fprintf(stderr, "error: FIFO input is supported only on POSIX builds\n");
    return -1;
#else
    struct stat st;
    if (stat(path.c_str(), &st) == -1) {
        fprintf(stderr, "error: failed to stat FIFO '%s': %s\n", path.c_str(), strerror(errno));
        return -1;
    }

    if (!S_ISFIFO(st.st_mode)) {
        fprintf(stderr, "error: '%s' is not a FIFO pipe\n", path.c_str());
        return -1;
    }

    int fd = open(path.c_str(), O_RDONLY);
    if (fd == -1) {
        fprintf(stderr, "error: failed to open FIFO '%s': %s\n", path.c_str(), strerror(errno));
    }

    return fd;
#endif
}

static int open_fifo_writer(const std::string & path) {
#ifdef _WIN32
    (void) path;
    fprintf(stderr, "error: FIFO output is supported only on POSIX builds\n");
    return -1;
#else
    struct stat st;
    if (stat(path.c_str(), &st) == -1) {
        fprintf(stderr, "error: failed to stat transcript FIFO '%s': %s\n", path.c_str(), strerror(errno));
        return -1;
    }
    if (!S_ISFIFO(st.st_mode)) {
        fprintf(stderr, "error: transcript path '%s' is not a FIFO\n", path.c_str());
        return -1;
    }

    int fd = open(path.c_str(), O_WRONLY | O_NONBLOCK);
    if (fd == -1) {
        if (errno != ENXIO) {
            fprintf(stderr, "error: failed to open transcript FIFO '%s': %s\n", path.c_str(), strerror(errno));
        }
    }
    return fd;
#endif
}

static bool fifo_write_text(int & fifo_fd, const std::string & path, const std::string & text) {
#ifdef _WIN32
    (void) fifo_fd;
    (void) path;
    (void) text;
    return false;
#else
    if (text.empty()) {
        return true;
    }

    static bool warned_no_reader = false;

    std::string payload = text;
    if (payload.back() != '\n') {
        payload.push_back('\n');
    }

    while (true) {
        if (fifo_fd == -1) {
            int new_fd = open_fifo_writer(path);
            if (new_fd == -1) {
                if (errno == ENXIO) {
                    if (!warned_no_reader) {
                        fprintf(stderr, "warning: waiting for reader on transcript FIFO '%s'\n", path.c_str());
                        warned_no_reader = true;
                    }
                    return true;
                }

                return false;
            }

            fifo_fd = new_fd;
            warned_no_reader = false;
        }

        const char * data = payload.data();
        size_t remaining = payload.size();

        while (remaining > 0) {
            ssize_t n = write(fifo_fd, data, remaining);
            if (n >= 0) {
                data      += n;
                remaining -= size_t(n);
                continue;
            }

            if (errno == EINTR) {
                continue;
            }

            if (errno == EPIPE) {
                close(fifo_fd);
                fifo_fd = -1;
                warned_no_reader = false;
                break;
            }

            fprintf(stderr, "error: failed to write transcript FIFO '%s': %s\n", path.c_str(), strerror(errno));
            return false;
        }

        if (remaining == 0) {
            return true;
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// FIFO audio input, drained continuously on a background thread.
//
// Previously the main loop read the FIFO only between whisper_full() calls.
// While inference ran, nobody drained the pipe; once the kernel buffer filled
// (64 KB = ~2 s of 16 kHz s16 audio) the *writer* blocked. In the EMS pipeline
// that writer shares an event loop with live WebRTC video, so video froze too.
//
// Now a reader thread copies samples into a bounded in-memory buffer as they
// arrive, and the main loop pops exactly n_samples_step samples per iteration,
// as before. If whisper falls behind by more than the buffer capacity, the
// oldest audio is dropped (and reported) instead of back-pressuring the writer.
// ---------------------------------------------------------------------------
#ifndef _WIN32
struct FifoAudioBuffer {
    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<int16_t>     samples;
    size_t                  max_samples = 0;
    size_t                  dropped     = 0;    // samples dropped since last report
    bool                    failed      = false;
};

static void fifo_reader_thread(std::shared_ptr<FifoAudioBuffer> buf, int fd, std::string path) {
    std::vector<uint8_t> chunk(8192);
    bool    have_odd = false; // a sample split across two read() calls
    uint8_t odd_byte = 0;

    while (true) {
        const ssize_t n = read(fd, chunk.data(), chunk.size());
        if (n > 0) {
            std::lock_guard<std::mutex> lock(buf->mtx);
            size_t i = 0;
            if (have_odd) {
                const uint8_t b[2] = { odd_byte, chunk[0] };
                int16_t s;
                memcpy(&s, b, sizeof(s));
                buf->samples.push_back(s);
                have_odd = false;
                i = 1;
            }
            for (; i + 1 < size_t(n); i += 2) {
                int16_t s;
                memcpy(&s, &chunk[i], sizeof(s));
                buf->samples.push_back(s);
            }
            if (i < size_t(n)) {
                odd_byte = chunk[i];
                have_odd = true;
            }
            while (buf->samples.size() > buf->max_samples) {
                buf->samples.pop_front();
                buf->dropped++;
            }
            buf->cv.notify_one();
            continue;
        }

        if (n == 0) {
            // Writer closed (e.g. stream restarted): wait for the next writer.
            close(fd);
            have_odd = false;
            fd = open_fifo_reader(path);
            if (fd == -1) {
                break;
            }
            continue;
        }

        if (errno == EINTR) {
            continue;
        }

        fprintf(stderr, "error: failed to read from FIFO '%s': %s\n", path.c_str(), strerror(errno));
        break;
    }

    if (fd != -1) {
        close(fd);
    }
    {
        std::lock_guard<std::mutex> lock(buf->mtx);
        buf->failed = true;
    }
    buf->cv.notify_all();
}

// Blocks until `samples_to_read` samples are buffered; false if the reader died.
static bool fifo_buffer_pop(FifoAudioBuffer & buf, size_t samples_to_read, std::vector<float> & dst) {
    std::unique_lock<std::mutex> lock(buf.mtx);
    buf.cv.wait(lock, [&] { return buf.samples.size() >= samples_to_read || buf.failed; });
    if (buf.samples.size() < samples_to_read) {
        return false;
    }

    if (buf.dropped > 0) {
        fprintf(stderr, "\nWARNING: transcription fell behind; dropped %.1f s of oldest FIFO audio\n\n",
                float(buf.dropped)/WHISPER_SAMPLE_RATE);
        buf.dropped = 0;
    }

    dst.resize(samples_to_read);
    constexpr float scale = 1.0f/32768.0f;
    auto it = buf.samples.begin();
    for (size_t i = 0; i < samples_to_read; ++i, ++it) {
        dst[i] = (*it)*scale;
    }
    buf.samples.erase(buf.samples.begin(), it);
    return true;
}
#endif

int main(int argc, char ** argv) {
    ggml_backend_load_all();

    whisper_params params;

    if (whisper_params_parse(argc, argv, params) == false) {
        return 1;
    }

    params.keep_ms   = std::min(params.keep_ms,   params.step_ms);
    params.length_ms = std::max(params.length_ms, params.step_ms);

    const int n_samples_step = (1e-3*params.step_ms  )*WHISPER_SAMPLE_RATE;
    const int n_samples_len  = (1e-3*params.length_ms)*WHISPER_SAMPLE_RATE;
    const int n_samples_keep = (1e-3*params.keep_ms  )*WHISPER_SAMPLE_RATE;
    const int n_samples_30s  = (1e-3*30000.0         )*WHISPER_SAMPLE_RATE;

    const bool use_vad = n_samples_step <= 0; // sliding window mode uses VAD
    const bool use_fifo = !params.fifo_path.empty();
    const bool use_text_fifo = !params.text_fifo_path.empty();

    if (use_fifo && use_vad) {
        fprintf(stderr, "error: FIFO mode requires a positive --step value\n");
        return 1;
    }

    const int n_new_line = !use_vad ? std::max(1, params.length_ms / params.step_ms - 1) : 1; // number of steps to print new line

    params.no_timestamps  = !use_vad;
    params.no_context    |= use_vad;
    params.max_tokens     = 0;

    // init audio

    std::unique_ptr<audio_async> audio;
    if (!use_fifo) {
        audio = std::make_unique<audio_async>(params.length_ms);
        if (!audio->init(params.capture_id, WHISPER_SAMPLE_RATE)) {
            fprintf(stderr, "%s: audio.init() failed!\n", __func__);
            return 1;
        }

        audio->resume();
    }

    int fifo_fd = -1;
#ifndef _WIN32
    auto fifo_buffer = std::make_shared<FifoAudioBuffer>();
#endif
    if (use_fifo) {
#ifdef _WIN32
        fprintf(stderr, "error: FIFO input is supported only on POSIX builds\n");
        return 1;
#else
        fifo_fd = open_fifo_reader(params.fifo_path);
        if (fifo_fd == -1) {
            return 1;
        }
        // Buffer up to 30 s (and at least 2 full windows) of audio while whisper_full() runs.
        fifo_buffer->max_samples = std::max(n_samples_30s, 2*(n_samples_len + n_samples_step));
        // The reader thread owns the fd from here on (it reopens it on writer restarts).
        std::thread(fifo_reader_thread, fifo_buffer, fifo_fd, params.fifo_path).detach();
        fifo_fd = -1;
#endif
    }

    int text_fifo_fd = -1;
#ifdef _WIN32
    if (use_text_fifo) {
        fprintf(stderr, "warning: transcript FIFO output is not supported on Windows builds\n");
    }
#endif

    // whisper init
    if (params.language != "auto" && whisper_lang_id(params.language.c_str()) == -1){
        fprintf(stderr, "error: unknown language '%s'\n", params.language.c_str());
        whisper_print_usage(argc, argv, params);
        exit(0);
    }

    struct whisper_context_params cparams = whisper_context_default_params();

    cparams.use_gpu    = params.use_gpu;
    cparams.flash_attn = params.flash_attn;

    struct whisper_context * ctx = whisper_init_from_file_with_params(params.model.c_str(), cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "error: failed to initialize whisper context\n");
        return 2;
    }

    std::vector<float> pcmf32    (n_samples_30s, 0.0f);
    std::vector<float> pcmf32_old;
    std::vector<float> pcmf32_new(n_samples_30s, 0.0f);

    std::vector<whisper_token> prompt_tokens;

    // print some info about the processing
    {
        fprintf(stderr, "\n");
        if (!whisper_is_multilingual(ctx)) {
            if (params.language != "en" || params.translate) {
                params.language = "en";
                params.translate = false;
                fprintf(stderr, "%s: WARNING: model is not multilingual, ignoring language and translation options\n", __func__);
            }
        }
        fprintf(stderr, "%s: processing %d samples (step = %.1f sec / len = %.1f sec / keep = %.1f sec), %d threads, lang = %s, task = %s, timestamps = %d ...\n",
                __func__,
                n_samples_step,
                float(n_samples_step)/WHISPER_SAMPLE_RATE,
                float(n_samples_len )/WHISPER_SAMPLE_RATE,
                float(n_samples_keep)/WHISPER_SAMPLE_RATE,
                params.n_threads,
                params.language.c_str(),
                params.translate ? "translate" : "transcribe",
                params.no_timestamps ? 0 : 1);

        if (!use_vad) {
            fprintf(stderr, "%s: n_new_line = %d, no_context = %d\n", __func__, n_new_line, params.no_context);
        } else {
            fprintf(stderr, "%s: using VAD, will transcribe on speech activity\n", __func__);
        }

        if (use_fifo) {
            fprintf(stderr, "%s: audio source: FIFO '%s' (16-bit PCM @ %d Hz)\n", __func__, params.fifo_path.c_str(), WHISPER_SAMPLE_RATE);
        }
        if (use_text_fifo) {
            fprintf(stderr, "%s: transcripts FIFO: '%s'\n", __func__, params.text_fifo_path.c_str());
        }

        fprintf(stderr, "\n");
    }

    int n_iter = 0;

    bool is_running = true;

    std::ofstream fout;
    if (params.fname_out.length() > 0) {
        fout.open(params.fname_out);
        if (!fout.is_open()) {
            fprintf(stderr, "%s: failed to open output file '%s'!\n", __func__, params.fname_out.c_str());
            return 1;
        }
    }

    wav_writer wavWriter;
    // save wav file
    if (params.save_audio) {
        // Get current date/time for filename
        time_t now = time(0);
        char buffer[80];
        strftime(buffer, sizeof(buffer), "%Y%m%d%H%M%S", localtime(&now));
        std::string filename = std::string(buffer) + ".wav";

        wavWriter.open(filename, WHISPER_SAMPLE_RATE, 16, 1);
    }
    printf("[Start speaking]\n");
    fflush(stdout);

    auto t_last  = std::chrono::high_resolution_clock::now();
    const auto t_start = t_last;

    auto emit_transcript = [&](const std::string & line) {
        if (!use_text_fifo || line.empty()) {
            return;
        }
#ifndef _WIN32
        fifo_write_text(text_fifo_fd, params.text_fifo_path, line);
#endif
    };

    // main audio loop
    while (is_running) {
        if (params.save_audio) {
            wavWriter.write(pcmf32_new.data(), pcmf32_new.size());
        }
        // handle Ctrl + C
        is_running = sdl_poll_events();

        if (!is_running) {
            break;
        }

        // process new audio

        if (!use_vad) {
            if (use_fifo) {
#ifndef _WIN32
                if (!fifo_buffer_pop(*fifo_buffer, n_samples_step, pcmf32_new)) {
#else
                if (true) {
#endif
                    fprintf(stderr, "%s: failed to read audio from FIFO\n", __func__);
                    break;
                }
            } else {
                while (true) {
                    // handle Ctrl + C
                    is_running = sdl_poll_events();
                    if (!is_running) {
                        break;
                    }
                    audio->get(params.step_ms, pcmf32_new);

                    if ((int) pcmf32_new.size() > 2*n_samples_step) {
                        fprintf(stderr, "\n\n%s: WARNING: cannot process audio fast enough, dropping audio ...\n\n", __func__);
                        audio->clear();
                        continue;
                    }

                    if ((int) pcmf32_new.size() >= n_samples_step) {
                        audio->clear();
                        break;
                    }

                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }

                if (!is_running) {
                    break;
                }
            }

            const int n_samples_new = pcmf32_new.size();

            // take up to params.length_ms audio from previous iteration
            const int n_samples_take = std::min((int) pcmf32_old.size(), std::max(0, n_samples_keep + n_samples_len - n_samples_new));

            //printf("processing: take = %d, new = %d, old = %d\n", n_samples_take, n_samples_new, (int) pcmf32_old.size());

            pcmf32.resize(n_samples_new + n_samples_take);

            for (int i = 0; i < n_samples_take; i++) {
                pcmf32[i] = pcmf32_old[pcmf32_old.size() - n_samples_take + i];
            }

            memcpy(pcmf32.data() + n_samples_take, pcmf32_new.data(), n_samples_new*sizeof(float));

            pcmf32_old = pcmf32;
        } else {
            if (use_fifo) {
                fprintf(stderr, "error: FIFO input does not support VAD mode\n");
                break;
            }

            const auto t_now  = std::chrono::high_resolution_clock::now();
            const auto t_diff = std::chrono::duration_cast<std::chrono::milliseconds>(t_now - t_last).count();

            if (t_diff < 2000) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));

                continue;
            }

            audio->get(2000, pcmf32_new);

            if (::vad_simple(pcmf32_new, WHISPER_SAMPLE_RATE, 1000, params.vad_thold, params.freq_thold, false)) {
                audio->get(params.length_ms, pcmf32);
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));

                continue;
            }

            t_last = t_now;
        }

        // run the inference
        {
            whisper_full_params wparams = whisper_full_default_params(params.beam_size > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);

            wparams.print_progress   = false;
            wparams.print_special    = params.print_special;
            wparams.print_realtime   = false;
            wparams.print_timestamps = !params.no_timestamps;
            wparams.translate        = params.translate;
            wparams.single_segment   = !use_vad;
            wparams.max_tokens       = params.max_tokens;
            wparams.language         = params.language.c_str();
            wparams.n_threads        = params.n_threads;
            wparams.beam_search.beam_size = params.beam_size;

            wparams.audio_ctx        = params.audio_ctx;

            wparams.tdrz_enable      = params.tinydiarize; // [TDRZ]

            // disable temperature fallback
            //wparams.temperature_inc  = -1.0f;
            wparams.temperature_inc  = params.no_fallback ? 0.0f : wparams.temperature_inc;

            wparams.prompt_tokens    = params.no_context ? nullptr : prompt_tokens.data();
            wparams.prompt_n_tokens  = params.no_context ? 0       : prompt_tokens.size();

            if (whisper_full(ctx, wparams, pcmf32.data(), pcmf32.size()) != 0) {
                fprintf(stderr, "%s: failed to process audio\n", argv[0]);
                return 6;
            }

            // print result;
            {
                if (!use_vad) {
                    printf("\33[2K\r");

                    // print long empty line to clear the previous line
                    printf("%s", std::string(100, ' ').c_str());

                    printf("\33[2K\r");
                } else {
                    const int64_t t1 = (t_last - t_start).count()/1000000;
                    const int64_t t0 = std::max(0.0, t1 - pcmf32.size()*1000.0/WHISPER_SAMPLE_RATE);

                    printf("\n");
                    printf("### Transcription %d START | t0 = %d ms | t1 = %d ms\n", n_iter, (int) t0, (int) t1);
                    printf("\n");
                }

                const int n_segments = whisper_full_n_segments(ctx);
                for (int i = 0; i < n_segments; ++i) {
                    const char * text = whisper_full_get_segment_text(ctx, i);

                    if (params.no_timestamps) {
                        printf("%s", text);
                        fflush(stdout);

                        std::string segment_text = text;
                        emit_transcript(segment_text);

                        if (params.fname_out.length() > 0) {
                            fout << text;
                        }
                    } else {
                        const int64_t t0 = whisper_full_get_segment_t0(ctx, i);
                        const int64_t t1 = whisper_full_get_segment_t1(ctx, i);

                        std::string output = "[" + to_timestamp(t0, false) + " --> " + to_timestamp(t1, false) + "]  " + text;

                        if (whisper_full_get_segment_speaker_turn_next(ctx, i)) {
                            output += " [SPEAKER_TURN]";
                        }

                        output += "\n";

                        printf("%s", output.c_str());
                        fflush(stdout);

                        emit_transcript(output);

                        if (params.fname_out.length() > 0) {
                            fout << output;
                        }
                    }
                }

                if (params.fname_out.length() > 0) {
                    fout << std::endl;
                }

                if (use_vad) {
                    printf("\n");
                    printf("### Transcription %d END\n", n_iter);
                }
            }

            ++n_iter;

            if (!use_vad && (n_iter % n_new_line) == 0) {
                printf("\n");

                // keep part of the audio for next iteration to try to mitigate word boundary issues
                pcmf32_old = std::vector<float>(pcmf32.end() - n_samples_keep, pcmf32.end());

                // Add tokens of the last full length segment as the prompt
                if (!params.no_context) {
                    prompt_tokens.clear();

                    const int n_segments = whisper_full_n_segments(ctx);
                    for (int i = 0; i < n_segments; ++i) {
                        const int token_count = whisper_full_n_tokens(ctx, i);
                        for (int j = 0; j < token_count; ++j) {
                            prompt_tokens.push_back(whisper_full_get_token_id(ctx, i, j));
                        }
                    }
                }
            }
            fflush(stdout);
        }
    }

    if (audio) {
        audio->pause();
    }

#ifndef _WIN32
    if (fifo_fd != -1) {
        close(fifo_fd);
    }
    if (text_fifo_fd != -1) {
        close(text_fifo_fd);
    }
#endif

    whisper_print_timings(ctx);
    whisper_free(ctx);

    return 0;
}
