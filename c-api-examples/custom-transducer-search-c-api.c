// c-api-examples/custom-transducer-search-c-api.c
//
// Runs greedy search over a streaming transducer through the custom search C
// API (kept encoder frames, decoder and joiner calls), and checks that it
// gives the same tokens as the recognizer's built-in greedy search.
//
// Usage:
//   ./custom-transducer-search-c-api encoder.onnx decoder.onnx joiner.onnx
//       tokens.txt foo.wav [foo2.wav ...]
//
// Exit status 0 if every file matches, 1 otherwise.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

#define MAX_TOKENS 4096

static char *g_syms[MAX_TOKENS];

// Token text as the recognizer's result writes it: the word-boundary
// marker U+2581 becomes a space.
static void AppendToken(char *dst, size_t size, const char *sym) {
  size_t len = strlen(dst);
  for (const char *p = sym; *p && len + 1 < size;) {
    if ((unsigned char)p[0] == 0xe2 && (unsigned char)p[1] == 0x96 &&
        (unsigned char)p[2] == 0x81) {
      dst[len++] = ' ';
      p += 3;
    } else {
      dst[len++] = *p++;
    }
  }
  dst[len] = '\0';
}

static int32_t LoadTokens(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) return 0;
  char line[512];
  int32_t n = 0;
  while (fgets(line, sizeof(line), f)) {
    char *sp = strrchr(line, ' ');
    if (!sp) continue;
    *sp = '\0';
    int32_t id = atoi(sp + 1);
    if (id >= 0 && id < MAX_TOKENS) {
      g_syms[id] = strdup(line);
      if (id + 1 > n) n = id + 1;
    }
  }
  fclose(f);
  return n;
}

// Greedy search over the kept encoder frames: at most one symbol per frame,
// <unk> treated as blank, as the built-in greedy search does.
static int32_t OwnGreedy(const SherpaOnnxOnlineRecognizer *recognizer,
                         const SherpaOnnxOnlineStream *stream, int32_t *ids,
                         int32_t max_ids) {
  int32_t context_size, vocab_size, decoder_dim, unk_id;
  if (SherpaOnnxOnlineRecognizerTransducerInfo(
          recognizer, &context_size, &vocab_size, &decoder_dim, &unk_id) != 0) {
    fprintf(stderr, "Not a supported transducer\n");
    exit(1);
  }

  int32_t dim = 0;
  int32_t num_frames = SherpaOnnxOnlineStreamNumEncoderFrames(stream, &dim);
  float *frames = malloc(sizeof(float) * (num_frames > 0 ? num_frames : 1) *
                         (dim > 0 ? dim : 1));
  int32_t taken =
      SherpaOnnxOnlineStreamTakeEncoderFrames(stream, frames, num_frames);
  if (taken != num_frames ||
      SherpaOnnxOnlineStreamNumEncoderFrames(stream, NULL) != 0) {
    fprintf(stderr, "Taking frames failed\n");
    exit(1);
  }

  int64_t *context = calloc(context_size, sizeof(int64_t));  // blanks
  float *decoder_out = malloc(sizeof(float) * decoder_dim);
  float *logits = malloc(sizeof(float) * vocab_size);
  SherpaOnnxOnlineRecognizerRunTransducerDecoder(recognizer, context, 1,
                                                 decoder_out);
  int32_t n = 0;
  for (int32_t t = 0; t != num_frames; ++t) {
    SherpaOnnxOnlineRecognizerRunTransducerJoiner(
        recognizer, frames + t * dim, dim, decoder_out, 1, logits);
    int32_t y = 0;
    for (int32_t k = 1; k != vocab_size; ++k) {
      if (logits[k] > logits[y]) y = k;
    }
    if (y != 0 && y != unk_id && n < max_ids) {
      ids[n++] = y;
      memmove(context, context + 1, sizeof(int64_t) * (context_size - 1));
      context[context_size - 1] = y;
      SherpaOnnxOnlineRecognizerRunTransducerDecoder(recognizer, context, 1,
                                                     decoder_out);
    }
  }
  free(frames);
  free(context);
  free(decoder_out);
  free(logits);
  return n;
}

int32_t main(int32_t argc, char *argv[]) {
  if (argc < 6) {
    fprintf(stderr,
            "Usage: %s encoder.onnx decoder.onnx joiner.onnx tokens.txt "
            "foo.wav [...]\n",
            argv[0]);
    return 1;
  }
  LoadTokens(argv[4]);

  SherpaOnnxOnlineRecognizerConfig config;
  memset(&config, 0, sizeof(config));
  config.model_config.transducer.encoder = argv[1];
  config.model_config.transducer.decoder = argv[2];
  config.model_config.transducer.joiner = argv[3];
  config.model_config.tokens = argv[4];
  config.model_config.num_threads = 1;
  config.model_config.provider = "cpu";
  config.feat_config.sample_rate = 16000;
  config.feat_config.feature_dim = 80;
  config.decoding_method = "greedy_search";

  const SherpaOnnxOnlineRecognizer *recognizer =
      SherpaOnnxCreateOnlineRecognizer(&config);
  if (!recognizer) {
    fprintf(stderr, "Failed to create recognizer\n");
    return 1;
  }

  int32_t mismatches = 0;
  for (int32_t a = 5; a < argc; ++a) {
    const SherpaOnnxWave *wave = SherpaOnnxReadWave(argv[a]);
    if (!wave) {
      fprintf(stderr, "Failed to read %s\n", argv[a]);
      return 1;
    }
    const SherpaOnnxOnlineStream *stream =
        SherpaOnnxCreateOnlineStream(recognizer);
    SherpaOnnxOnlineStreamSetOption(stream, "keep_encoder_out", "1");
    SherpaOnnxOnlineStreamAcceptWaveform(stream, wave->sample_rate,
                                         wave->samples, wave->num_samples);
    // 0.3 s of tail padding, as the other streaming examples add.
    int32_t tail_n = wave->sample_rate * 3 / 10;
    float *tail = calloc(tail_n, sizeof(float));
    SherpaOnnxOnlineStreamAcceptWaveform(stream, wave->sample_rate, tail,
                                         tail_n);
    free(tail);
    SherpaOnnxOnlineStreamInputFinished(stream);
    while (SherpaOnnxIsOnlineStreamReady(recognizer, stream)) {
      SherpaOnnxDecodeOnlineStream(recognizer, stream);
    }

    const SherpaOnnxOnlineRecognizerResult *r =
        SherpaOnnxGetOnlineStreamResult(recognizer, stream);

    int32_t ids[MAX_TOKENS];
    int32_t n = OwnGreedy(recognizer, stream, ids, MAX_TOKENS);

    static char own[65536];
    static char builtin[65536];
    own[0] = builtin[0] = '\0';
    for (int32_t i = 0; i != n; ++i) AppendToken(own, sizeof(own), g_syms[ids[i]]);
    for (int32_t i = 0; i != r->count; ++i) {
      AppendToken(builtin, sizeof(builtin), r->tokens_arr[i]);
    }
    int32_t same = (n == r->count) && strcmp(own, builtin) == 0;
    printf("%s %s\n  built-in:%s\n  own:     %s\n", same ? "OK  " : "DIFF",
           argv[a], builtin, own);
    mismatches += !same;

    SherpaOnnxDestroyOnlineRecognizerResult(r);
    SherpaOnnxDestroyOnlineStream(stream);
    SherpaOnnxFreeWave(wave);
  }
  SherpaOnnxDestroyOnlineRecognizer(recognizer);
  printf("%d of %d files differ\n", mismatches, argc - 5);
  return mismatches == 0 ? 0 : 1;
}
