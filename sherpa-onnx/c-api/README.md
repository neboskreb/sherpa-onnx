# Introduction


## View doc

You can find documentation for C API and CXX API at the following address:
<https://k2-fsa.github.io/sherpa/onnx/c-api/html/index.html>

## Generate doc

```bash
sudo apt install doxygen graphviz      # Ubuntu/Debian
brew install doxygen graphviz          # macOS
```

```bash
doxygen ./Doxyfile
```

## Custom transducer search (fork addition)

These functions let a caller run its own search over a streaming transducer,
for example a beam search constrained by a grammar, using the models the
recognizer already loaded. See the "Custom transducer search" group in
`c-api.h` for details.

| Function | Purpose |
|---|---|
| `SherpaOnnxOnlineStreamSetOption(stream, "keep_encoder_out", "1")` | Keep each decoded chunk's encoder output in the stream |
| `SherpaOnnxOnlineStreamNumEncoderFrames` | Number of kept frames, and the frame size |
| `SherpaOnnxOnlineStreamTakeEncoderFrames` | Copy the oldest kept frames out and drop them from the stream |
| `SherpaOnnxOnlineRecognizerTransducerInfo` | Context size, vocabulary size, decoder output size, `<unk>` id |
| `SherpaOnnxOnlineRecognizerRunTransducerDecoder` | Decoder output for a batch of token contexts |
| `SherpaOnnxOnlineRecognizerRunTransducerJoiner` | Raw joiner logits for a batch of (encoder frame, decoder output) pairs |

The recognizer's own search still runs, so its results stay available. Only
zipformer-style transducers are supported (not NeMo transducers).

`c-api-examples/custom-transducer-search-c-api.c` runs greedy search through
these calls and checks it against the built-in greedy search:

```bash
./custom-transducer-search-c-api encoder.onnx decoder.onnx joiner.onnx tokens.txt foo.wav
```
