#!/usr/bin/env bash
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ]; then
  echo "Error: docs/install.sh is for macOS (Darwin) only." >&2
  exit 1
fi

ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then
  ASSET_PATTERN="arm64-mac\\.zip"
elif [ "$ARCH" = "x86_64" ]; then
  ASSET_PATTERN="(-x64-mac|-mac)\\.zip"
else
  echo "Unsupported macOS architecture: $ARCH" >&2
  exit 1
fi

RELEASE_API="https://api.github.com/repos/Pratham-Solanki911/cuedeck/releases/latest"
echo "Fetching latest CueDeck macOS release metadata ($ARCH)..."
RELEASE_JSON="$(curl -fsSL "$RELEASE_API")"

ASSET_URL="$(
  printf '%s' "$RELEASE_JSON" | python3 -c '
import json, re, sys
data = json.load(sys.stdin)
pattern = re.compile(sys.argv[1])
urls = [a.get("browser_download_url", "") for a in data.get("assets", [])]
match = next((u for u in urls if pattern.search(u)), None)
if not match:
    match = next((u for u in urls if u.endswith("-mac.zip")), None)
if not match:
    sys.exit(1)
print(match)
' "$ASSET_PATTERN"
)" || {
  echo "Error: Could not find a macOS .zip release asset for architecture $ARCH." >&2
  exit 1
}

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

ARCHIVE_PATH="$TMP_DIR/CueDeck-mac.zip"
EXTRACT_DIR="$TMP_DIR/extracted"
mkdir -p "$EXTRACT_DIR"

echo "Downloading $ASSET_URL..."
curl -fsSL -o "$ARCHIVE_PATH" "$ASSET_URL"

echo "Extracting CueDeck.app..."
ditto -xk "$ARCHIVE_PATH" "$EXTRACT_DIR"

APP_SRC="$(find "$EXTRACT_DIR" -maxdepth 3 -name "CueDeck.app" -type d | head -n 1)"
if [ -z "$APP_SRC" ]; then
  echo "Error: CueDeck.app not found inside downloaded archive." >&2
  exit 1
fi

if [ -w "/Applications" ]; then
  INSTALL_DIR="/Applications"
else
  INSTALL_DIR="$HOME/Applications"
  mkdir -p "$INSTALL_DIR"
  echo "Note: /Applications is not writable without sudo; installing to $INSTALL_DIR instead."
fi

TARGET_APP="$INSTALL_DIR/CueDeck.app"
rm -rf "$TARGET_APP"
ditto "$APP_SRC" "$TARGET_APP"

xattr -cr "$TARGET_APP"
codesign --verify --deep --strict "$TARGET_APP"

echo "CueDeck installed to $TARGET_APP — launching now!"
open "$TARGET_APP"
