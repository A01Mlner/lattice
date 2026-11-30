#!/bin/sh
# Install lattice (`lat`): prebuilt release binary by default, or build from source.
#
#   curl -fsSL https://raw.githubusercontent.com/YOUR_GITHUB_USER/lattice/main/scripts/install.sh | sh
#   curl -fsSL .../install.sh | sh -s -- --full        # all 25 languages
#   ./scripts/install.sh --from-source [--full]        # build from a local checkout
set -eu

REPO="${LAT_REPO:-YOUR_GITHUB_USER/lattice}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
FULL=0
MODE=release

usage() {
  cat <<USAGE
Usage: install.sh [--release | --from-source | --local] [--full] [--help]

  --release       Download a prebuilt binary from GitHub Releases (default)
  --from-source   Build from the local Cargo checkout (needs cmake + libclang);
                  --local is an alias
  --full          Install the all-languages build (25 extractors)
  -h, --help      Show this help

Environment:
  INSTALL_DIR     Destination directory (default: \$HOME/.local/bin)
  LAT_REPO        GitHub repo to download from (default: $REPO)
USAGE
}

for arg in "$@"; do
  case "$arg" in
    --release) MODE=release ;;
    --from-source|--local) MODE=source ;;
    --full) FULL=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

next_steps() {
  cat <<NEXT

Installed lattice and lat into $INSTALL_DIR
(make sure it is on your PATH)

Next steps:
  lat model install bge-small    # local neural embeddings (optional)
  lat init                       # index this repo
  lat init-ai --always-on        # wire up AI coding agents
NEXT
}

if [ "$MODE" = source ]; then
  script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
  root=$(dirname "$script_dir")
  [ -f "$root/Cargo.toml" ] || { echo "error: no Cargo.toml found; --from-source needs a local checkout" >&2; exit 1; }
  if [ "$FULL" = 1 ]; then
    (cd "$root" && cargo build --release --features all-languages)
  else
    (cd "$root" && cargo build --release)
  fi
  mkdir -p "$INSTALL_DIR"
  cp "$root/target/release/lattice" "$INSTALL_DIR/lattice"
  cp "$root/target/release/lattice" "$INSTALL_DIR/lat"
  next_steps
  exit 0
fi

os=$(uname -s)
arch=$(uname -m)
case "$os" in
  Darwin) os_part=apple-darwin ;;
  Linux) os_part=unknown-linux-gnu ;;
  *) echo "error: unsupported OS '$os' (use the Windows .zip from the Releases page)" >&2; exit 1 ;;
esac
case "$arch" in
  arm64|aarch64) arch_part=aarch64 ;;
  x86_64|amd64) arch_part=x86_64 ;;
  *) echo "error: unsupported architecture '$arch'" >&2; exit 1 ;;
esac
target="$arch_part-$os_part"
case "$target" in
  aarch64-apple-darwin|x86_64-unknown-linux-gnu|aarch64-unknown-linux-gnu) ;;
  *) echo "error: no prebuilt binary for $target; try --from-source" >&2; exit 1 ;;
esac

name=lattice
[ "$FULL" = 1 ] && name=lattice-full
archive="$name-$target.tar.gz"
base="https://github.com/$REPO/releases/latest/download"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "Downloading $archive ..."
curl -fsSL "$base/$archive" -o "$tmp/$archive"
curl -fsSL "$base/SHA256SUMS.txt" -o "$tmp/SHA256SUMS.txt"

expected=$(awk -v f="$archive" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS.txt")
[ -n "$expected" ] || { echo "error: $archive not listed in SHA256SUMS.txt" >&2; exit 1; }
if command -v sha256sum >/dev/null 2>&1; then
  actual=$(sha256sum "$tmp/$archive" | awk '{print $1}')
else
  actual=$(shasum -a 256 "$tmp/$archive" | awk '{print $1}')
fi
[ "$expected" = "$actual" ] || { echo "error: SHA-256 mismatch for $archive" >&2; exit 1; }

mkdir -p "$INSTALL_DIR"
tar -xzf "$tmp/$archive" -C "$tmp"
cp "$tmp/lattice" "$INSTALL_DIR/lattice"
cp "$tmp/lat" "$INSTALL_DIR/lat"
chmod +x "$INSTALL_DIR/lattice" "$INSTALL_DIR/lat"
next_steps
