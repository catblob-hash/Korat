# Korat brand visuals

The mark is a K with a cat's head in profile cut out where the strokes meet: two vector paths and one dot. Graphite
is `#343D47`, silver is `#E9EDF1`.

The upper arm ends in the top of the cat's head. The forehead curve falls to 45 degrees, runs straight on, and a
round corner (radius 1.2 on the 128-unit grid) turns it up into the arm's lower edge, itself at 45 degrees. The
lower-right stroke stands apart from the stem and is rounded only at the chin.

## App icon

- `hicolor/scalable/apps/korat.svg` is the icon. `marks/korat-dark.svg` is the same on a dark tile. Outside the
  rounded corners both are transparent.
- `hicolor/` holds PNGs at 16, 20, 22, 24, 32, 48, 64, 96, 128, 192, 256 and 512 pixels; a Linux desktop entry can use
  `Icon=korat`. `korat-1024.png` is the large picture.
- `optical/` holds the drawings for small sizes. At 16, 20 and 22 pixels the eye is left out and the outline is
  simplified (22 uses the 20-pixel drawing). At 24, 32, 48 and 64 pixels the eye is enlarged.

## Marks and wordmark

In `marks/`, the `korat-k` files are the K alone on a transparent ground, and the `wordmark` files are the whole
"Korat" wordmark. `on-light` is for light backgrounds, `on-dark` for dark ones. Every letter is a vector path, so no
font is needed. There is also a single-colour version that takes `currentColor`, a silhouette without the eye, and a
small symbolic icon.

`preview/` shows everything on both grounds.

## Rebuilding

The PNGs, the previews and the app's icon files are made from the SVG sources by `build.py`:

```sh
uv run --with pillow --with resvg-py Korat-Profile/build.py
```

It also writes the desktop app's icons into `app/icons/`: `Korat.icns` for macOS (the mark on Apple's icon grid,
needs macOS's `iconutil`), `korat.ico` for Windows (the program and its installer) and `window.png` for the window on
Linux. After changing a path, change it in every SVG that carries it, run the script, and commit the results.
