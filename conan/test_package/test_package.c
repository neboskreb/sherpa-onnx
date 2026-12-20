// Links the C API, including the custom transducer search functions.
#include <stdio.h>

#include "sherpa-onnx/c-api/c-api.h"

int main(void) {
  printf("sherpa-onnx %s\n", SherpaOnnxGetVersionStr());
  // Without a recognizer these must fail cleanly.
  if (SherpaOnnxOnlineRecognizerTransducerInfo(NULL, NULL, NULL, NULL,
                                               NULL) != -1) {
    return 1;
  }
  if (SherpaOnnxOnlineStreamNumEncoderFrames(NULL, NULL) != 0) return 1;
  return 0;
}
