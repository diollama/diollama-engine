ARG DEV_IMAGE=diollama-gem5-dev
FROM ${DEV_IMAGE}
WORKDIR /dyn/SoCmulator
ARG ENGINE_COMMIT
ARG GEM5_COMMIT
ARG MODEL_VARIANT
ARG COMPILER_ABI
ENV ENGINE_COMMIT=${ENGINE_COMMIT} GEM5_COMMIT=${GEM5_COMMIT} MODEL_VARIANT=${MODEL_VARIANT} \
    COMPILER_ABI="${COMPILER_ABI}"
COPY . .
RUN BUILDER_IMAGE_ID=warmup tools/build-sdk.sh --profile gemmini --hardware tests/hardware.json --out /tmp/base \
    && rm -r /tmp/base
LABEL org.diollama.builder="${ENGINE_COMMIT}" org.diollama.gem5="${GEM5_COMMIT}" \
      org.diollama.abi="${COMPILER_ABI}"
ENTRYPOINT ["/dyn/SoCmulator/tools/build-model.sh"]
