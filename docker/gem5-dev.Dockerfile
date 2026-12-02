# gem5-dev: native build environment for DioLlama's gem5 (RISC-V) and
# RISC-V Linux test programs.
#
#   docker build -f docker/gem5-dev.Dockerfile -t diollama-gem5-dev .
#   docker run --rm -it -v "$PWD":/src -w /src diollama-gem5-dev
#
# gem5 v26 needs C++20 and Python 3.10+; Ubuntu 24.04 provides GCC 13 and
# Python 3.12. The riscv64-linux-gnu cross compiler builds static SE-mode
# binaries.
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git m4 scons cmake ninja-build pkg-config \
        gcc-riscv64-unknown-elf picolibc-riscv64-unknown-elf \
        python3 python3-dev python-is-python3 \
        zlib1g-dev libprotobuf-dev protobuf-compiler libgoogle-perftools-dev \
        libboost-all-dev libhdf5-serial-dev libpng-dev libelf-dev \
        gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu's picolibc ships no rv64gc (rv64imafdc/lp64d) multilib. Point it at
# rv64iafd/lp64d: same lp64d ABI, the library just avoids M/C instructions.
RUN cd /usr/lib/picolibc/riscv64-unknown-elf/lib \
    && mkdir -p rv64imafdc release/rv64imafdc \
    && ln -s ../rv64iafd/lp64d rv64imafdc/lp64d \
    && ln -s ../rv64iafd/lp64d release/rv64imafdc/lp64d

WORKDIR /src
