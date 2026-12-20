"""Conan recipe for the sherpa-onnx fork: the shared C API libraries with the
custom transducer search functions (see sherpa-onnx/c-api/README.md).

    conan create conan --build=missing

The sources are the fork at the tag named by `version`.
"""
from conan import ConanFile
from conan.tools.cmake import CMake, CMakeToolchain, cmake_layout
from conan.tools.scm import Git


class SherpaOnnxConan(ConanFile):
    name = "sherpa-onnx"
    version = "2.0.4-fork.1"
    license = "Apache-2.0"
    url = "https://github.com/neboskreb/sherpa-onnx"
    description = ("sherpa-onnx shared C API, with stream encoder frames and "
                   "decoder/joiner calls for custom transducer search")
    topics = ("speech-recognition", "onnx", "asr")
    package_type = "shared-library"
    settings = "os", "arch", "compiler", "build_type"

    def layout(self):
        cmake_layout(self)

    def package_id(self):
        # Consumers use the C API only, so the C++ standard they build with
        # does not matter.
        self.info.settings.rm_safe("compiler.cppstd")

    def source(self):
        git = Git(self)
        git.clone(url=f"{self.url}.git", target=".",
                  args=["--depth", "1", "--branch", f"v{self.version}"])

    def generate(self):
        tc = CMakeToolchain(self)
        tc.cache_variables["BUILD_SHARED_LIBS"] = True
        tc.cache_variables["SHERPA_ONNX_ENABLE_C_API"] = True
        tc.cache_variables["SHERPA_ONNX_ENABLE_PYTHON"] = False
        tc.cache_variables["SHERPA_ONNX_ENABLE_TESTS"] = False
        tc.cache_variables["SHERPA_ONNX_ENABLE_PORTAUDIO"] = False
        tc.cache_variables["SHERPA_ONNX_ENABLE_WEBSOCKET"] = False
        tc.cache_variables["SHERPA_ONNX_ENABLE_BINARY"] = False
        tc.cache_variables["SHERPA_ONNX_BUILD_C_API_EXAMPLES"] = False
        tc.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        CMake(self).install()

    def package_info(self):
        self.cpp_info.libs = ["sherpa-onnx-c-api", "onnxruntime"]
        self.cpp_info.set_property("cmake_file_name", "sherpa-onnx")
        self.cpp_info.set_property("cmake_target_name", "sherpa-onnx::c-api")
