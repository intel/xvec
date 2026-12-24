FROM mcr.microsoft.com/devcontainers/base:ubuntu-24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential clang clang-format cmake curl gdb libboost-test-dev xz-utils \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o vscode -g vscode /opt/intel-sde

ENV CXX=clang++
ENV PATH="/opt/intel-sde:${PATH}"
