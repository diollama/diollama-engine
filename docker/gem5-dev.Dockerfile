# gem5-dev: native build environment for DioLlama's gem5 (RISC-V) and
# RISC-V Linux test programs.
#
#   docker build -f docker/gem5-dev.Dockerfile -t diollama-gem5-dev .
#   docker run --rm -it -v "$PWD":/src -w /src diollama-gem5-dev
#
# gem5 v26 needs C++20 and Python 3.10+; Ubuntu 24.04 provides GCC 13 and
# Python 3.12. The riscv64-linux-gnu cross compiler builds static SE-mode
# binaries.
ARG DEV_BASE=ubuntu:24.04
FROM ${DEV_BASE}

ARG DEBIAN_FRONTEND=noninteractive
ARG PACKAGES_INSTALLED=0
RUN set -e; set -- \
        build-essential ca-certificates git m4 scons cmake ninja-build pkg-config \
        gcc-riscv64-unknown-elf picolibc-riscv64-unknown-elf \
        python3 python3-dev python-is-python3 \
        zlib1g-dev libprotobuf-dev protobuf-compiler libgoogle-perftools-dev \
        libboost-all-dev libhdf5-dev libpng-dev libelf-dev \
        gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
    ; if [ "$PACKAGES_INSTALLED" = 1 ]; then \
        for package do test "$(dpkg-query -W -f='${Status}' "$package")" = "install ok installed"; done; \
    else \
        apt-get update && apt-get install -y --no-install-recommends "$@" && rm -rf /var/lib/apt/lists/*; \
    fi

# Ubuntu's picolibc ships no rv64gc (rv64imafdc/lp64d) multilib. Point it at
# rv64iafd/lp64d: same lp64d ABI, the library just avoids M/C instructions.
RUN --network=none cd /usr/lib/picolibc/riscv64-unknown-elf/lib \
    && mkdir -p rv64imafdc release/rv64imafdc \
    && ln -sfn ../rv64iafd/lp64d rv64imafdc/lp64d \
    && ln -sfn ../rv64iafd/lp64d release/rv64imafdc/lp64d

WORKDIR /src
