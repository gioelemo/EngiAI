# Documentation diagrams

Excalidraw scenes and the SVGs the docs embed.

| File | Role |
|---|---|
| `*.excalidraw` | the source — open at [excalidraw.com](https://excalidraw.com) to edit by hand |
| `*.svg` | what the docs reference; committed, never built |

## Regenerating

```bash
python3 scripts/generate_excalidraw_diagrams.py   # spec -> .excalidraw
bash    scripts/export_excalidraw_svg.sh          # .excalidraw -> .svg  (needs Node)
```

The SVGs are **committed rather than rendered at build time**, so the docs build
needs no Node and no browser. `docs/requirements.txt` stays at Sphinx plus four
small packages, which is what lets a hosted build finish in seconds.

Editing a scene by hand at excalidraw.com is fine — re-export with the second
command. Re-running the first command overwrites hand edits, since it rebuilds
the scene from the spec in the script.

## Two things the export does on your behalf

**It strips the remote fonts.** `excalidraw_export` writes `@font-face` rules
that fetch Virgil and Cascadia from `excalidraw.com`, which would make every
documentation page view hit a third party and hang when offline — a 30-second
timeout, measured. The export script removes them and substitutes a local
handwriting stack. The hand-drawn look comes from the stroke geometry, not the
font, so little is lost.

**It computes text geometry.** The exporter lays bound text out from the stored
`x`/`y`/`width`/`height` rather than re-measuring it, so a two-line label in a
20px-tall text element renders its lines on top of each other.
`generate_excalidraw_diagrams.py` sizes text from its line count for this
reason; a scene written by hand elsewhere will not have that problem, because
Excalidraw itself sets those fields.
