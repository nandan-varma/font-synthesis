## Model data and training

Training needs the
[IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)
(free registration).

Download these archives and place them in the repository root:

- `lineStrokes-all.tar.gz` — https://fki.tic.heia-fr.ch/DBs/iamOnDB/data/lineStrokes-all.tar.gz
- `ascii-all.tar.gz` — https://fki.tic.heia-fr.ch/DBs/iamOnDB/data/ascii-all.tar.gz

`scripts/prepare_data.py` extracts them into:

```
model/data/
├── blacklist.npy
├── raw/
│   ├── ascii/
│   └── lineStrokes/
└── processed/          # generated: x.npy, x_len.npy, c.npy, c_len.npy
```

`model/data/raw/` and `model/data/processed/` are gitignored.

From the repository root:

```bash
python scripts/prepare_data.py     # extract archives + build processed arrays
python -m handwriting.train        # writes checkpoints to model/checkpoint/
```

Or run the whole pipeline (extract → prepare → train → proof SVG):

```bash
bash overnight.sh
```

Training takes roughly 8–10 hours on an M4 Air (see `handwriting/config.py`);
checkpoints are saved every 500 steps to `model/checkpoint/` and resume
automatically from `latest.pt`.

`model/style/` holds the 13 reference styles (`0`–`12`) used for style
priming; they are inputs to generation, not trained model weights.
