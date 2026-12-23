FROM diollama-gem5-dev
WORKDIR /dyn/SoCmulator
ARG ENGINE_COMMIT
ARG GEM5_COMMIT
ARG MODEL_VARIANT
ARG COMPILER_ABI
ENV ENGINE_COMMIT=${ENGINE_COMMIT} GEM5_COMMIT=${GEM5_COMMIT} MODEL_VARIANT=${MODEL_VARIANT} \
    COMPILER_ABI="${COMPILER_ABI}"
COPY . .
RUN mkdir /tmp/empty && BUILDER_IMAGE_ID=warmup tools/build-model.sh --profile-dir /tmp/empty --out /tmp/base \
    && rm -r /tmp/base /tmp/empty
LABEL org.diollama.builder="${ENGINE_COMMIT}" org.diollama.gem5="${GEM5_COMMIT}" \
      org.diollama.abi="${COMPILER_ABI}"
ENTRYPOINT ["/dyn/SoCmulator/tools/build-model.sh"]
