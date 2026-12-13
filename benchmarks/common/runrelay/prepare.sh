#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:?profile: h20|6000d}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TEMPLATE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$PROFILE" in
  h20) TARGET="$ROOT/.runrelay.h20.json"; SOURCE="$TEMPLATE/h20.json" ;;
  6000d) TARGET="$ROOT/.runrelay.6000d.json"; SOURCE="$TEMPLATE/6000d.json" ;;
  *) echo "Unknown profile: $PROFILE" >&2; exit 2 ;;
esac

if [[ -e "$TARGET" ]]; then
  echo "Refusing to overwrite existing config: $TARGET" >&2
  exit 1
fi

cp "$SOURCE" "$TARGET"
echo "Created $TARGET"
echo "Edit host and GPU UUID placeholders, then run: runrelay --config $TARGET doctor"
