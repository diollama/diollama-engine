FROM diollama-gem5-dev
WORKDIR /dyn/SoCmulator
ARG ENGINE_COMMIT
ARG GEM5_COMMIT
ARG MODEL_VARIANT
ENV ENGINE_COMMIT=${ENGINE_COMMIT} GEM5_COMMIT=${GEM5_COMMIT} MODEL_VARIANT=${MODEL_VARIANT}
COPY . .
RUN mkdir /tmp/empty && BUILDER_IMAGE_ID=warmup tools/build-model.sh --profile-dir /tmp/empty --out /tmp/base \
    && rm -r /tmp/base /tmp/empty
LABEL org.diollama.builder="${ENGINE_COMMIT}" org.diollama.gem5="${GEM5_COMMIT}"
ENTRYPOINT ["/dyn/SoCmulator/tools/build-model.sh"]
