# rattle-serve container images. Build from a directory that holds the release
# binary and its verdict, after verifying both against SHA256SUMS:
#
#   chmod 0755 rattle-serve-linux-x86_64-v3
#   docker build --target direct --platform linux/amd64 --tag rattle-serve .
#   docker run --rm --init --publish 127.0.0.1:8080:8080 \
#     --mount type=bind,source=/path/to/models,target=/models,readonly \
#     rattle-serve -m /models/model.gguf --host 0.0.0.0 --port 8080
#
# TIER selects the binary: v3 (AVX2, the default) or v4 (AVX-512 VNNI).

ARG TIER=v3

# Stage "direct" for x86-64 hosts. No base OS image is pulled. COPY preserves
# the executable mode set by the installer or release tarball. The image holds the
# proved static-PIE executable and the verdict it is byte-identical to.
FROM scratch AS direct
ARG TIER
COPY rattle-serve-linux-x86_64-${TIER} /rattle-serve
COPY rattle-serve-linux-x86_64-${TIER}.verdict /rattle-serve.verdict
USER 65534:65534
EXPOSE 8080
ENTRYPOINT ["/rattle-serve"]

# Stage "emulated": for hosts that are not x86-64, such as Apple Silicon.
# The image is native to the host and runs the x86-64 binary under QEMU user
# emulation. QEMU implements AVX2 but not AVX-512, so use TIER=v3 here.
# Build it with: docker build --target emulated --tag rattle-serve:emulated .
FROM alpine:3 AS emulated
# Install the emulator from Alpine package repositories.
RUN apk add --no-cache qemu-x86_64
COPY --from=direct /rattle-serve /rattle-serve
COPY --from=direct /rattle-serve.verdict /rattle-serve.verdict
USER 65534:65534
EXPOSE 8080
ENTRYPOINT ["qemu-x86_64", "-cpu", "max", "/rattle-serve"]

# Preserve the direct image as the default for builds without --target.
FROM direct AS default
