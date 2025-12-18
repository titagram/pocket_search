# Build Stage
FROM rust:1.83-bookworm as builder

WORKDIR /app
COPY . .

# Install dependencies needed for some crates (like build-essential, clean environment)
RUN apt-get update && apt-get install -y build-essential libssl-dev pkg-config

# Build release
RUN cargo build --release

# Runtime Stage
FROM debian:bookworm-slim

# Install runtime dependencies
# OpenSSL is often needed
RUN apt-get update && apt-get install -y libssl-dev ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy binary
COPY --from=builder /app/target/release/pocket_search /app/pocket_search

# Create data dir
RUN mkdir -p /app/data
ENV DATA_DIR=/app/data

# Exposure

EXPOSE 3000

# Run
CMD ["./pocket_search"]
