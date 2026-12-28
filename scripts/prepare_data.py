#!/usr/bin/env python3
"""
Prepare IAM On-Line Handwriting data for training.

Usage:
    python scripts/prepare_data.py              # extract archives + process data
    python scripts/prepare_data.py --extract-only  # extract archives only

Required archives in project root:
    lineStrokes-all.tar.gz   (download from IAM On-Line database)
    ascii-all.tar.gz         (download from IAM On-Line database)

Register at: https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database
"""

import argparse
import os
import sys
import tarfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handwriting.alphabet import MAX_CHAR_LEN, MAX_STROKE_LEN, alphabet  # noqa: E402
from handwriting.draw import align, coords_to_offsets, denoise, normalize  # noqa: E402

PROCESSED_DIR = "model/data/processed"
RAW_DIR = "model/data/raw"

_alpha_to_num = {c: i for i, c in enumerate(alphabet)}


# ── Archive extraction ──────────────────────────────────────────────────────

def _safe_extract_tar(tar: tarfile.TarFile, dest_path: Path) -> None:
    dest_root = dest_path.resolve()
    for member in tar.getmembers():
        target = (dest_root / member.name).resolve()
        if target != dest_root and not target.is_relative_to(dest_root):
            raise ValueError(f"Refusing to extract outside {dest_root}: {member.name}")
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"Refusing to extract non-regular file: {member.name}")
    try:
        tar.extractall(dest_path, filter="data")
    except TypeError:  # Python < 3.12 has no filter parameter
        tar.extractall(dest_path)


def _extract(archive: str, dest: str):
    if not os.path.exists(archive):
        return False
    dest_path = Path(dest)
    if dest_path.exists() and any(dest_path.iterdir()):
        print(f"  Already extracted: {archive}")
        return True
    print(f"  Extracting {archive} → {dest}/")
    dest_path.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as t:
        _safe_extract_tar(t, dest_path)
    print("    Done.")
    return True


def extract_archives():
    print("Extracting archives...")
    _extract("lineStrokes-all.tar.gz", os.path.join(RAW_DIR, "lineStrokes"))
    _extract("ascii-all.tar.gz",       os.path.join(RAW_DIR, "ascii"))


# ── Stroke processing ───────────────────────────────────────────────────────

def get_stroke_sequence(filename: str) -> np.ndarray | None:
    try:
        root = ElementTree.parse(filename).getroot()
    except (OSError, ElementTree.ParseError):
        return None
    stroke_sets = [e for e in root if e.tag == 'StrokeSet']
    if not stroke_sets:
        return None
    coords = []
    for stroke in stroke_sets[0]:
        for i, pt in enumerate(stroke):
            coords.append([int(pt.attrib['x']), -int(pt.attrib['y']),
                           int(i == len(stroke) - 1)])
    if not coords:
        return None
    coords = np.array(coords, dtype=np.float32)
    coords = align(coords)
    coords = denoise(coords)
    offsets = coords_to_offsets(coords)[:MAX_STROKE_LEN]
    return normalize(offsets)


def _encode(s: str) -> np.ndarray:
    return np.array([_alpha_to_num.get(c, 0) for c in s] + [0], dtype=np.int8)


def _parse_ascii(filename: str):
    with open(filename, 'r', errors='replace') as f:
        text = f.read()
    text = text.replace(r'%%%%%%%%%%%', '\n')
    parts = [p.strip() for p in text.split('\n')]
    try:
        idx = parts.index('CSR:')
        lines = [l.strip() for l in parts[idx + 2:] if l.strip()]
    except ValueError:
        lines = []
    return [_encode(l)[:MAX_CHAR_LEN] for l in lines]


def _collect():
    ascii_root = os.path.join(RAW_DIR, "ascii")
    ls_root    = os.path.join(RAW_DIR, "lineStrokes")
    blacklist  = set()
    bl_path = "model/data/blacklist.npy"
    if os.path.exists(bl_path):
        blacklist = set(np.load(bl_path, allow_pickle=True))

    stroke_fnames, transcriptions = [], []
    for dirpath, dirnames, filenames in os.walk(ascii_root):
        if dirnames:
            continue
        for fname in sorted(filenames):
            if fname.startswith('.') or not fname.endswith('.txt'):
                continue
            full = os.path.join(dirpath, fname)
            if full.endswith('z01-000z.txt'):
                continue

            stem = os.path.splitext(fname)[0]
            last = stem[-1] if stem[-1].isalpha() else ''
            rel_dir = os.path.relpath(dirpath, ascii_root)
            ls_dir = os.path.join(ls_root, rel_dir)
            prefix = os.path.split(dirpath)[-1] + last + '-'
            if not os.path.isdir(ls_dir):
                continue

            ls_files = sorted(f for f in os.listdir(ls_dir) if f.startswith(prefix))
            if not ls_files:
                continue

            seqs = _parse_ascii(full)
            if len(seqs) != len(ls_files):
                continue

            for seq, lsf in zip(seqs, ls_files):
                if lsf in blacklist:
                    continue
                stroke_fnames.append(os.path.join(ls_dir, lsf))
                transcriptions.append(seq)

    return stroke_fnames, transcriptions


# ── Main prepare ────────────────────────────────────────────────────────────

def prepare():
    print("Collecting sample list...")
    fnames, transcriptions = _collect()
    n = len(fnames)
    print(f"Found {n} samples — processing...")

    x     = np.zeros([n, MAX_STROKE_LEN, 3], dtype=np.float32)
    x_len = np.zeros([n], dtype=np.int16)
    c     = np.zeros([n, MAX_CHAR_LEN],    dtype=np.int8)
    c_len = np.zeros([n], dtype=np.int8)
    valid = np.zeros([n], dtype=bool)

    for i, (sfname, ci) in enumerate(zip(fnames, transcriptions)):
        if i % 500 == 0:
            print(f"  {i}/{n}")
        strokes = get_stroke_sequence(sfname)
        if strokes is None:
            continue
        if np.any(np.linalg.norm(strokes[:, :2], axis=1) > 60):
            continue
        valid[i] = True
        x[i, :len(strokes)] = strokes
        x_len[i] = len(strokes)
        cl = min(len(ci), MAX_CHAR_LEN)
        c[i, :cl] = ci[:cl]
        c_len[i] = cl

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    np.save(f"{PROCESSED_DIR}/x.npy",     x[valid])
    np.save(f"{PROCESSED_DIR}/x_len.npy", x_len[valid])
    np.save(f"{PROCESSED_DIR}/c.npy",     c[valid])
    np.save(f"{PROCESSED_DIR}/c_len.npy", c_len[valid])
    print(f"Saved {valid.sum()} valid samples → {PROCESSED_DIR}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract-only", action="store_true",
                    help="Only extract archives, skip numpy processing")
    args = ap.parse_args()

    extract_archives()
    if not args.extract_only:
        ascii_dir = os.path.join(RAW_DIR, "ascii")
        ls_dir    = os.path.join(RAW_DIR, "lineStrokes")
        if not os.path.isdir(ascii_dir) or not os.path.isdir(ls_dir):
            print("\nERROR: Missing IAM On-Line stroke data.")
            print("Register at: https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database")
            print("Download and place in project root:")
            print("  lineStrokes-all.tar.gz")
            print("  ascii-all.tar.gz")
            raise SystemExit(1)
        prepare()
