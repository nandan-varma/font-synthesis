# font-synthesis

Synthesize handwriting stroke sequences from text with a recurrent neural
network, and render them as SVG. This is the model half of the handwriting
pipeline; the web app that embeds the resulting handwriting fonts and renders
PDFs lives in the sibling repo
[`handwriting`](https://github.com/nandan-varma/handwriting).

```
text ──▶ font-synthesis (this repo): Graves LSTM + MDN RNN ──▶ pen strokes ──▶ SVG
                                                                   │
                                                                   ▼
                                                TTF handwriting fonts in handwriting/public/fonts/
                                                                   │
                                                                   ▼
                                          handwriting: pdf-lib + fontkit ──▶ downloadable PDF
```

`font-synthesis` generates the handwriting itself (stroke sequences, SVG
renders, and reference styles). The sibling `handwriting` app embeds the
handwriting fonts derived from this project and layers text into PDFs in the
browser. Converting synthesized strokes/SVGs into TTF font files is currently
a manual step outside this repository; the TTF assets are checked into
`handwriting/public/fonts/`.

## Demo

![usage demo](img/usage_demo.svg)

![all star](img/all_star.svg)

![downtown](img/downtown.svg)

![give up](img/give_up.svg)

## How it works

The model follows Alex Graves'
[Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850).
This repository started from Sean Vasquez's TensorFlow implementation
([`sjvasquez/handwriting-synthesis`](https://github.com/sjvasquez/handwriting-synthesis))
and was rewritten in PyTorch for Apple Silicon/CPU/CUDA.

Architecture (`handwriting/model.py`, defaults in `handwriting/config.py`):

- 3 stacked LSTM layers with 512 hidden units each, with LayerNorm after each
- Window-based soft attention with 10 mixture components that scans the input
  character sequence as strokes are generated
- Bivariate Gaussian mixture (MDN) output head with 30 components predicting
  `(dx, dy)` pen offsets at each timestep
- Bernoulli output head predicting pen-up events (end of stroke)
- Vocabulary of 73 symbols (`handwriting/alphabet.py`): a null terminator, space,
  digits, a subset of punctuation, and upper/lowercase letters (uppercase
  `Q`, `X`, `Z` are not in the alphabet)

At inference time the model can generate from scratch or be primed with a
reference stroke sequence (`model/style/style-N-strokes.npy` +
`style-N-chars.npy`) to mimic a handwriting style. The `bias` parameter
sharpens the mixture weights and narrows the Gaussian variances, trading
randomness for legibility.

## Installation

Python 3.10+ is required. PyTorch is a large dependency; use a virtualenv.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt        # or: pip install -e .
# optional extras:
pip install -e ".[pdf]"                # svglib + reportlab for pdf.py
pip install -e ".[gui]"                # cairosvg for GUI.py (plus system tkinter)
```

Run commands from the repository root: default paths for checkpoints
(`model/checkpoint/`) and styles (`model/style/`) are relative to the current
working directory.

## Checkpoints

**No pretrained checkpoint is included in this repository.** `model/checkpoint/`
is gitignored; you must train a model (see below) or pass your own checkpoint
with `--checkpoint` / `checkpoint_path`. `model/style/` ships 13 reference
styles (`0`–`12`), extracted from the IAM On-Line dataset.

## Quickstart (after training or with your own checkpoint)

```bash
python main.py "Hello there, this is handwriting" --style 0 --bias 0.75 -o output.svg
printf "Father time, I'm running late\nSeconds drift into the night" | python main.py -o output.svg
```

Python API:

```python
from handwriting import generate, draw_svg

lines = [
    "Father time, I'm running late",
    "Seconds drift into the night",
]
strokes = generate(
    lines=lines,
    biases=[0.75] * len(lines),
    styles=[9] * len(lines),  # style index 0-12, or None
)
draw_svg(
    strokes,
    lines,
    "output.svg",
    stroke_colors=["black"] * len(lines),
    stroke_widths=[2] * len(lines),
)
```

Each line is sampled independently and stacked vertically in the SVG.

## API parameters

`generate(lines, checkpoint_path=None, biases=None, styles=None, style_dir="model/style", device=None)`

| Parameter | Type | Description |
|---|---|---|
| `lines` | `list[str]` | Lines to render. Max **75 characters per line**. Only characters in `handwriting/alphabet.py` are accepted else `ValueError`. |
| `checkpoint_path` | `str \| None` | Checkpoint `.pt` file. Defaults to `latest.pt` / newest `model-*.pt` in `model/checkpoint/`; raises `FileNotFoundError` if none exist. |
| `biases` | `list[float] \| None` | Per-line legibility bias (one per line). Defaults to `0.5` per line. Higher values (e.g. `0.75`) are neater; lower values are more chaotic. Must be finite. |
| `styles` | `list[int] \| None` | Per-line style index (`0`–`12`). Missing style files raise `FileNotFoundError`. `None` generates without priming. |
| `style_dir` | `str` | Directory containing `style-N-strokes.npy` / `style-N-chars.npy`. |
| `device` | `torch.device \| None` | Defaults to MPS, then CUDA, then CPU. |

`draw_svg(strokes, lines, filename, stroke_colors=None, stroke_widths=None)`
validates that all per-line lists have the same length, uses `'black'` colors
and width `2` by default, and writes a standalone SVG.

Validation rules: one bias and one style per line if provided; lines longer
than 75 characters, unsupported characters, missing style indices, and
non-finite biases raise instead of failing silently or generating garbage.

## GUI

```bash
python GUI.py
```

Type one or more lines into the text box and click **Generate**. The
synthesized handwriting is rendered inline (requires `tkinter`, `pillow`, and
`cairosvg`; `pip install -e ".[gui]"`) and writes
`img/generated_handwriting.svg`. Errors (for example unsupported characters)
are shown in a dialog.

## PDF export

`pdf.py` converts a generated SVG to PDF using `svglib` and `reportlab`:

```bash
pip install -e ".[pdf]"
python pdf.py output.svg output.pdf
python pdf.py output.svg output.pdf --fix-paths   # strip leading "M0,0 " from paths
```

`--fix-paths` works on a temporary copy; the input SVG is not modified.

## Style reference

Styles `0`–`12` are pre-extracted from the IAM dataset and stored in
`model/style/`:

- `style-N-strokes.npy` — reference stroke sequence used to prime the LSTM state
- `style-N-chars.npy` — corresponding character labels for the attention mechanism

The loader combines the style transcript with the requested line so attention
advances past the style text during priming and onto the new text during
generation. To add a style, place a matching pair of `.npy` files in
`model/style/` using the same format (strokes of shape `(T, 3)` with
`(dx, dy, pen-up)`, chars as a UTF-8 byte string).

## Training from scratch

Training requires the
[IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)
(free registration).

**1. Download these two archives** and place them in the repository root:

- `lineStrokes-all.tar.gz` — line stroke XML files (~100 MB)
- `ascii-all.tar.gz` — ASCII transcriptions (~5 MB)

**2. Prepare the data** (extracts archives into `model/data/raw/` and writes
`model/data/processed/{x,x_len,c,c_len}.npy`):

```bash
python scripts/prepare_data.py
# or: bash overnight.sh   # extract -> prepare -> train -> proof SVG
```

Optional: `model/data/blacklist.npy` contains 300 sample filenames excluded as
low-quality (loaded with `allow_pickle=True`).

**3. Train:**

```bash
python -m handwriting.train \
  --lstm-size 512 --output-mixtures 30 --attention-mixtures 10 \
  --batch-size 32 --grad-accum 2 --lr 1e-4 --steps 60000
# or simply: bash overnight.sh
```

Training uses AdamW + OneCycleLR over the specified number of optimizer steps
(default 60,000 micro-steps with gradient accumulation 2 → effective batch 64;
~8–10 h on an M4 Air per the config comment). Checkpoints are written to
`model/checkpoint/model-<step>.pt` every 500 steps plus `latest.pt`, and
include model, optimizer, and scheduler state so training resumes cleanly.
Device is auto-selected (MPS → CUDA → CPU). See `model/README.md` for the data
layout.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use small randomly initialized models and temporary fixtures; no
checkpoint or IAM download is needed.

## Constraints

- Lines must be ≤ 75 characters.
- Only characters in `handwriting/alphabet.py` are valid; unsupported
  characters raise `ValueError`.
- No pretrained model weights are bundled; `generate()` requires a trained
  checkpoint.
- Quality of output depends on training; the checked-in style files are
  reference styles only, not model weights.
