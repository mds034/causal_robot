#!/usr/bin/env bash
# PyPI has no pybullet wheel for macOS arm64, and its source build fails on recent macOS SDKs: the bundled zlib
# defines `fdopen` as a macro that clashes with the SDK's declaration. This builds a patched wheel into panda arm/wheels/,
# which pyproject.toml lists under [tool.uv] find-links. Linux and Intel macOS get pybullet from PyPI instead.
set -euo pipefail
VERSION=3.2.7
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
URL=$(curl -s "https://pypi.org/pypi/pybullet/$VERSION/json" \
  | python3 -c 'import json,sys;print([u["url"] for u in json.load(sys.stdin)["urls"] if u["packagetype"]=="sdist"][0])')
curl -sSL -o "$WORK/pybullet.tar.gz" "$URL"
tar xzf "$WORK/pybullet.tar.gz" -C "$WORK"
SRC="$WORK/pybullet-$VERSION"
# drop the `#define fdopen(fd, mode) NULL` fallback inside the MACOS / TARGET_OS_MAC branch
sed -i '' '128s|.*|/* fdopen exists on modern macOS */|' "$SRC/examples/ThirdPartyLibs/zlib/zutil.h"
SDK=$(xcrun --show-sdk-path)
SDKROOT=$SDK CFLAGS="-isysroot $SDK" CXXFLAGS="-isysroot $SDK -I$SDK/usr/include/c++/v1" \
  uv build --wheel -p "${PYTHON:-3.12}" -o "$ROOT/wheels" "$SRC"
