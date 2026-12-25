FROM rust:1-bookworm AS build
WORKDIR /src
COPY token-budget/src /src/token-budget/src
COPY token-budget/vendor /src/token-budget/vendor
COPY backend/Cargo.toml backend/Cargo.lock /src/backend/
COPY backend/src /src/backend/src
WORKDIR /src/backend
RUN cargo test --locked && cargo build --locked --release

FROM debian:bookworm-slim
LABEL org.opencontainers.image.source="https://github.com/zongseung/exo-custom-agent"
COPY --from=build /src/backend/target/release/nemotron-agent /usr/local/bin/nemotron-agent
COPY token-budget/vendor/codex/LICENSE token-budget/vendor/codex/NOTICE token-budget/vendor/codex/ORIGIN /usr/share/doc/nemotron-agent/codex/
ENV BIND=0.0.0.0:8787 TOKENIZER_PATH=/config/tokenizer.json RAYON_NUM_THREADS=2
USER 65532:65532
EXPOSE 8787
ENTRYPOINT ["/usr/local/bin/nemotron-agent"]
