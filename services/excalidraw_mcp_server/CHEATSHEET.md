# Excalidraw element format

Returned by `read_me()`. Everything below is what *this* server accepts — it is
stricter than Excalidraw's own format, because elements it cannot render are
rejected rather than drawn as nothing.

`elements` is always a **JSON array, passed as a string**. No comments, no
trailing commas.

## The five element types

Coordinates are scene units with **y increasing downwards**. `x`/`y` is the
top-left corner (for `text`, the top-left of the text box).

```json
{"type": "rectangle", "x": 100, "y": 100, "width": 200, "height": 100}
{"type": "ellipse",   "x": 100, "y": 100, "width": 150, "height": 150}
{"type": "diamond",   "x": 100, "y": 100, "width": 150, "height": 100}
{"type": "text",      "x": 100, "y": 100, "text": "Hello", "fontSize": 20}
{"type": "arrow",     "x": 300, "y": 150, "width": 200, "height": 0,
                      "points": [[0, 0], [200, 0]], "endArrowhead": "arrow"}
{"type": "line",      "x": 100, "y": 300, "width": 200, "height": 0,
                      "points": [[0, 0], [200, 0]]}
```

Only `type` is required. Anything omitted takes an Excalidraw default:
`strokeColor` `#1e1e1e`, `backgroundColor` `transparent`, `fillStyle` `solid`,
`strokeWidth` 2, `roughness` 1, `opacity` 100. The canvas background is white.

`points` are offsets **relative to the element's own x/y**, so the first pair is
almost always `[0, 0]`.

## Labels — prefer these over separate text

Any rectangle, ellipse, diamond or arrow takes a `label`. The text is centred
automatically and the container grows to fit, which is both fewer elements and
better looking than positioning text by hand.

```json
{"type": "rectangle", "x": 100, "y": 100, "width": 200, "height": 80,
 "roundness": {"type": 3},
 "backgroundColor": "#a5d8ff", "fillStyle": "solid",
 "label": {"text": "Beam", "fontSize": 20}}
```

Use a standalone `text` element only for titles and free-floating annotations.
Its `x` is the **left edge**, so to centre it at `cx` use
`x = cx - (len(text) * fontSize * 0.5) / 2`.

## Connecting shapes

Bind an arrow to the shapes it joins and it follows them if they move:

```json
{"type": "arrow", "id": "a1", "x": 300, "y": 150,
 "width": 150, "height": 0, "points": [[0, 0], [150, 0]],
 "endArrowhead": "arrow",
 "startBinding": {"elementId": "b1", "fixedPoint": [1, 0.5]},
 "endBinding":   {"elementId": "b2", "fixedPoint": [0, 0.5]}}
```

`fixedPoint` is a fraction of the bound shape's box:
top `[0.5, 0]`, bottom `[0.5, 1]`, left `[0, 0.5]`, right `[1, 0.5]`.

`endArrowhead` accepts `arrow`, `bar`, `dot`, `triangle`, or `null` for none.

## Ids

Every element gets an `id`. Supply your own, or let the server assign `el-0`,
`el-1`, … — either way `draw_elements` returns the ids in `ids`, and those are
what `delete_elements` and arrow bindings refer to. A supplied id that is
already taken on that canvas is replaced with a fresh one, so ids never
collide silently.

## Colours

Pastel fills read well against the white canvas:

| Fill | Hex | Stroke to pair with |
|---|---|---|
| blue | `#a5d8ff` | `#4a9eed` |
| green | `#b2f2bb` | `#22c55e` |
| yellow | `#fff3bf` | `#f59e0b` |
| red | `#ffc9c9` | `#ef4444` |
| purple | `#d0bfff` | `#8b5cf6` |
| teal | `#c3fae8` | `#0d9488` |

A fill only shows with `"fillStyle": "solid"` alongside it.

## Sizing

The canvas is displayed at roughly 700 px wide. Practical minimums:

- font size **16** for labels and body text, **20** for titles
- **120 × 60** for a labelled shape
- 20–30 units of gap between neighbours

Prefer a few large elements over many small ones.

## Working incrementally

`draw_elements` defaults to `mode="append"`, so a complex diagram can be built
over several calls — which also keeps each payload well under the size cap.
Use `mode="replace"` to start the canvas over, `delete_elements(ids)` to remove
specific things, and `clear_canvas()` to empty it.

`get_canvas()` reports what is currently there, including anything the *user*
drew by hand. Its `synced_from_ui_at` says when the user last sent their
drawing across; if that is null, you are seeing only your own elements.

## A complete example

Two labelled boxes joined by a bound arrow:

```json
[
  {"type": "rectangle", "id": "b1", "x": 100, "y": 100, "width": 200, "height": 90,
   "roundness": {"type": 3}, "backgroundColor": "#a5d8ff", "fillStyle": "solid",
   "label": {"text": "Load", "fontSize": 20}},
  {"type": "rectangle", "id": "b2", "x": 450, "y": 100, "width": 200, "height": 90,
   "roundness": {"type": 3}, "backgroundColor": "#b2f2bb", "fillStyle": "solid",
   "label": {"text": "Beam", "fontSize": 20}},
  {"type": "arrow", "id": "a1", "x": 300, "y": 145, "width": 150, "height": 0,
   "points": [[0, 0], [150, 0]], "endArrowhead": "arrow",
   "startBinding": {"elementId": "b1", "fixedPoint": [1, 0.5]},
   "endBinding": {"elementId": "b2", "fixedPoint": [0, 0.5]}}
]
```
