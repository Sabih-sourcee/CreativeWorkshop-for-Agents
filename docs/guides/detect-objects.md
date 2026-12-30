# Find named objects in a picture

Name what to look for. The result is a list of boxes, not a cut-out.

```sh
bin/cw run image.analyze.detect-objects photo.jpg --objects "person, car" -o objects.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

```json
{
  "width": 640,
  "height": 480,
  "count": 1,
  "objects": [
    { "label": "person", "score": 0.82, "box": { "x": 120, "y": 40, "width": 180, "height": 400 } }
  ]
}
```

`box` is in pixels: `x` and `y` are the top-left corner. `score` is how sure the match is, from 0 to 1. `count` is 0 when none of the names are in the picture.

`--objects` is required. Several names go in one list. `--confidence` is 0.35 unless you change it: lower finds more and makes more mistakes. A small or tightly cropped portrait may need a lower value. `--limit` keeps at most that many boxes, best first, and defaults to 50.

To cut the matches out instead of listing them, use `image.segment.text`. Names are in English, a few words each. The first run of this provider downloads the models it shares with the other picture utilities. Later runs work offline.
