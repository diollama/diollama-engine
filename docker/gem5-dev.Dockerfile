# gem5-dev: native build environment for SoCmulator's gem5 (RISC-V) and
# RISC-V Linux test programs.
#
#   docker build -f docker/gem5-dev.Dockerfile -t socm-gem5-dev .
#   docker run --rm -it -v "$PWD":/src -w /src socm-gem5-dev
#
# gem5 v26 needs C++20 and Python 3.10+; Ubuntu 24.04 provides GCC 13 and
# Python 3.12. The riscv64-linux-gnu cross compiler builds static SE-mode
# binaries.
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git m4 scons cmake ninja-build pkg-config \
        python3 python3-dev python-is-python3 \
        zlib1g-dev libprotobuf-dev protobuf-compiler libgoogle-perftools-dev \
        libboost-all-dev libhdf5-serial-dev libpng-dev libelf-dev \
        gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
