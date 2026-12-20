# Build environment for the Conan package: Debian bookworm, so the libraries
# match a bookworm runtime (glibc 2.36, GCC 12 libstdc++).
#
#   docker build -t sherpa-onnx-conan conan
#   docker run --rm -v "$HOME/.conan2-bookworm:/root/.conan2" -v "$PWD/conan:/recipe" \
#       sherpa-onnx-conan conan create /recipe --build=missing
FROM debian:bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake g++ make git ca-certificates \
        python3 python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/conan \
    && /opt/conan/bin/pip install --no-cache-dir "conan>=2.0,<3" \
    && /opt/conan/bin/conan profile detect
ENV PATH=/opt/conan/bin:$PATH
