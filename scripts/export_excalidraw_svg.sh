#!/usr/bin/env bash
# Export every assets/diagrams/*.excalidraw scene to a committed SVG.
#
# Run after scripts/generate_excalidraw_diagrams.py, or after editing a scene by
# hand at excalidraw.com. Needs Node; the docs build does not, because the SVGs
# are committed rather than rendered at build time.
#
# The exporter writes `@font-face` rules that fetch Virgil and Cascadia from
# excalidraw.com, which would make every docs page view hit a third party and
# hang offline. Those rules are stripped here and the text falls back to a local
# handwriting stack -- the hand-drawn look comes from the stroke geometry, not
# the font.
set -euo pipefail

DIR="$(cd "$(dirname "$0")/.." && pwd)/assets/diagrams"
FALLBACK='Segoe Print, Bradley Hand, Chilanka, Comic Sans MS, cursive'

for scene in "$DIR"/*.excalidraw; do
    name="$(basename "$scene" .excalidraw)"
    npx -y excalidraw_export "$scene" >/dev/null
    python3 - "$DIR/$name.excalidraw.svg" "$DIR/$name.svg" "$FALLBACK" <<'PY'
import pathlib, re, sys
src, dst, fallback = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
svg = re.sub(r"@font-face\s*\{.*?\}", "", src.read_text(), flags=re.S)
svg = re.sub(r'font-family="(Virgil|Cascadia)"', f'font-family="{fallback}"', svg)
svg = re.sub(r"\n\s*\n+", "\n", svg)
assert "excalidraw.com/" not in svg, "a remote font reference survived"
# Exactly one trailing newline: pre-commit's end-of-file-fixer adds one
# otherwise, and every re-export would then dirty the tree.
dst.write_text(svg.rstrip("\n") + "\n")
src.unlink()
PY
    echo "Exported: assets/diagrams/$name.svg"
done
