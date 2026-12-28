import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import xml.etree.ElementTree as ET

from handwriting import draw_svg, generate
from handwriting.alphabet import MAX_CHAR_LEN, VOCAB_SIZE, alphabet, encode
from handwriting.config import Config
from handwriting.draw import (
    align,
    coords_to_offsets,
    denoise,
    normalize,
    offsets_to_coords,
)
from handwriting.generate import _find_checkpoint, load_model
from handwriting.loss import mdn_loss
from handwriting.model import HandwritingRNN


TINY = dict(lstm_size=8, output_mixtures=2, attention_mixtures=2, vocab_size=VOCAB_SIZE)


def _tiny_model():
    torch.manual_seed(0)
    model = HandwritingRNN(**TINY)
    model.eval()
    return model


def _tiny_checkpoint(path):
    model = _tiny_model()
    torch.save(
        {
            "step": 1,
            "model": model.state_dict(),
            "optimizer": {},
            "scheduler": {},
            "config": {k: v for k, v in TINY.items()},
        },
        path,
    )


class AlphabetTest(unittest.TestCase):
    def test_vocab_size_matches_alphabet(self):
        self.assertEqual(VOCAB_SIZE, len(alphabet))
        self.assertEqual(Config().vocab_size, VOCAB_SIZE)
        model = HandwritingRNN(**{**TINY})
        self.assertEqual(model.vocab_size, VOCAB_SIZE)

    def test_encode_valid_and_null_terminated(self):
        encoded = encode("Hi there!")
        self.assertEqual(encoded.dtype, np.int64)
        self.assertEqual(encoded[-1], 0)
        expected = [alphabet.index(c) for c in "Hi there!"] + [0]
        self.assertEqual(encoded.tolist(), expected)

    def test_encode_empty(self):
        self.assertEqual(encode("").tolist(), [0])

    def test_encode_rejects_unsupported_characters(self):
        for text in ["Q", "X", "Z", "é", "@", "😀"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    encode(text)

    def test_all_alphabet_indices_fit_model_vocab(self):
        c = torch.arange(VOCAB_SIZE, dtype=torch.long).unsqueeze(0)
        c_oh = torch.nn.functional.one_hot(c, VOCAB_SIZE)
        self.assertEqual(tuple(c_oh.shape), (1, VOCAB_SIZE, VOCAB_SIZE))


class DrawTest(unittest.TestCase):
    def test_normalize_handles_empty_positive_norms(self):
        offsets = np.zeros((5, 3), dtype=np.float32)
        result = normalize(offsets)
        self.assertTrue(np.isfinite(result).all())

    def test_normalize_scales_by_median_positive_norm(self):
        offsets = np.array(
            [[0, 0, 1], [2, 0, 0], [0, 4, 0], [0, 0, 1]], dtype=np.float32
        )
        result = normalize(offsets)
        norms = np.linalg.norm(result[1:, :2], axis=1)
        self.assertAlmostEqual(float(np.median(norms[norms > 0])), 1.0, places=5)
        self.assertTrue(np.allclose(result[0], [0, 0, 1]))

    def test_offsets_and_coords_roundtrip(self):
        offsets = np.array(
            [[0, 0, 1], [1, 2, 0], [-0.5, 0.25, 0], [0, 1, 1]], dtype=np.float32
        )
        coords = offsets_to_coords(offsets)
        roundtrip = coords_to_offsets(coords)
        self.assertTrue(np.allclose(offsets, roundtrip))
        self.assertEqual(roundtrip.dtype, np.float32)

    def test_align_removes_linear_slope(self):
        x = np.linspace(0, 10, 20)
        coords = np.stack([x, 0.5 * x + 10], axis=1)
        aligned = align(coords)
        self.assertAlmostEqual(float(np.std(aligned[:, 1])), 0.0, places=5)

    def test_denoise_preserves_shape_and_pen_up(self):
        rng = np.random.default_rng(0)
        coords = np.zeros((20, 3), dtype=np.float32)
        coords[:, :2] = np.cumsum(rng.normal(size=(20, 2)), axis=0)
        coords[:, 2] = 0
        coords[9, 2] = 1
        coords[19, 2] = 1
        result = denoise(coords)
        self.assertEqual(result.shape, coords.shape)
        self.assertTrue(np.array_equal(result[:, 2], coords[:, 2]))

    def test_draw_svg_writes_paths_with_styles(self):
        offsets = np.zeros((12, 3), dtype=np.float32)
        offsets[1:, 0] = 0.1
        offsets[1:, 1] = 0.05
        strokes = [offsets, offsets.copy()]
        lines = ["hello", ""]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.svg"
            draw_svg(
                strokes,
                lines,
                str(out),
                stroke_colors=["red", "blue"],
                stroke_widths=[1, 3],
            )
            root = ET.parse(out).getroot()
            paths = [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "path"]
            self.assertEqual(len(paths), 1)
            self.assertEqual(paths[0].attrib["stroke"], "red")
            self.assertEqual(paths[0].attrib["stroke-width"], "1")

    def test_draw_svg_rejects_mismatched_lengths(self):
        offsets = np.zeros((3, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                draw_svg([offsets], ["a", "b"], str(Path(tmp) / "x.svg"))
            with self.assertRaises(ValueError):
                draw_svg(
                    [offsets],
                    ["a"],
                    str(Path(tmp) / "x.svg"),
                    stroke_colors=["red", "blue"],
                )
            with self.assertRaises(ValueError):
                draw_svg(
                    [offsets],
                    ["a"],
                    str(Path(tmp) / "x.svg"),
                    stroke_widths=[1, 2],
                )


class LossTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.params = torch.randn(2, 5, 6 * 3 + 1)
        self.targets = torch.randn(2, 5, 3)
        self.targets[..., 2] = (self.targets[..., 2] > 0).float()
        self.lengths = torch.tensor([3, 4])

    def test_loss_is_finite_and_differentiable(self):
        params = self.params.clone().requires_grad_(True)
        loss = mdn_loss(params, self.targets, self.lengths)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(params.grad)

    def test_padded_timesteps_do_not_affect_loss(self):
        base = mdn_loss(self.params, self.targets, self.lengths)
        changed = self.targets.clone()
        changed[0, 3:, :] += 100.0
        changed[1, 4:, :] -= 100.0
        altered = mdn_loss(self.params, changed, self.lengths)
        self.assertTrue(torch.allclose(base, altered))


class ModelTest(unittest.TestCase):
    def test_forward_shape(self):
        model = _tiny_model()
        x = torch.randn(2, 5, 3)
        c = torch.randint(0, VOCAB_SIZE, (2, 4))
        c_len = torch.tensor([4, 3])
        out = model(x, c, c_len)
        self.assertEqual(tuple(out.shape), (2, 5, 6 * TINY["output_mixtures"] + 1))

    def test_sample_returns_pen_offsets(self):
        model = _tiny_model()
        torch.manual_seed(1)
        c = torch.tensor([[1, 2, 3, 0]])
        strokes = model.sample(c=c, c_len=4, bias=0.5, max_steps=8, device=torch.device("cpu"))
        self.assertEqual(strokes.ndim, 2)
        self.assertEqual(strokes.shape[1], 3)
        self.assertGreaterEqual(strokes.shape[0], 1)
        self.assertLessEqual(strokes.shape[0], 8)
        self.assertTrue(np.isfinite(strokes).all())
        self.assertTrue(set(np.unique(strokes[:, 2])).issubset({0.0, 1.0}))


class GenerateTest(unittest.TestCase):
    def create_style_dir(self, root):
        style_dir = Path(root) / "styles"
        style_dir.mkdir()
        strokes = np.zeros((6, 3), dtype=np.float32)
        strokes[1:, 0] = 0.1
        strokes[:, 2] = 0
        strokes[-1, 2] = 1
        np.save(style_dir / "style-0-strokes.npy", strokes)
        np.save(style_dir / "style-0-chars.npy", np.array(b"hello world"))
        return style_dir

    def test_validation_errors_happen_before_checkpoint_load(self):
        cases = [
            (dict(lines=[]), ValueError),
            (dict(lines=["a" * (MAX_CHAR_LEN + 1)]), ValueError),
            (dict(lines=["bad@char"]), ValueError),
            (dict(lines=["ok"], biases=[0.5, 0.5]), ValueError),
            (dict(lines=["ok"], biases=[float("nan")]), ValueError),
            (dict(lines=["ok"], styles=[1, 2]), ValueError),
            (dict(lines=["ok"], styles=["0"]), TypeError),
            (dict(lines=["ok"], styles=[99]), FileNotFoundError),
        ]
        for kwargs, exc in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(exc):
                    generate(**kwargs)
        with self.assertRaises(ValueError):
            generate(lines=["ok"], biases=[])

    def test_generate_with_tiny_checkpoint_and_style(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "tiny.pt"
            _tiny_checkpoint(ckpt_path)
            style_dir = self.create_style_dir(tmp)
            results = generate(
                lines=["Hi"],
                checkpoint_path=str(ckpt_path),
                biases=[0.5],
                styles=[0],
                style_dir=str(style_dir),
                device=torch.device("cpu"),
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].shape[1], 3)
            self.assertGreater(results[0].shape[0], 0)

    def test_generate_without_style(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "tiny.pt"
            _tiny_checkpoint(ckpt_path)
            results = generate(
                lines=["Hi"],
                checkpoint_path=str(ckpt_path),
                device=torch.device("cpu"),
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].shape[1], 3)

    def test_load_model_reads_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "tiny.pt"
            _tiny_checkpoint(ckpt_path)
            model = load_model(str(ckpt_path), device=torch.device("cpu"))
            self.assertEqual(model.lstm_size, TINY["lstm_size"])
            self.assertEqual(model.output_mixtures, TINY["output_mixtures"])
            self.assertFalse(model.training)

    def test_find_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                _find_checkpoint(tmp)
            for step in (100, 200):
                torch.save({"step": step}, Path(tmp) / f"model-{step}.pt")
            self.assertEqual(
                Path(_find_checkpoint(tmp)).name, "model-200.pt"
            )
            torch.save(
                {"step": 100, "path": str(Path(tmp) / "model-100.pt")},
                Path(tmp) / "latest.pt",
            )
            self.assertEqual(
                Path(_find_checkpoint(tmp)).name, "model-100.pt"
            )


class TrainSmokeTest(unittest.TestCase):
    def _make_data(self, root):
        data_dir = Path(root) / "data"
        data_dir.mkdir()
        n, t, c_len = 8, 20, 10
        rng = np.random.default_rng(0)
        x = np.zeros((n, t, 3), dtype=np.float32)
        x[:, 1:, :2] = rng.normal(scale=0.1, size=(n, t - 1, 2))
        x[:, :, 2] = 0
        x[:, -1, 2] = 1
        c = np.ones((n, c_len), dtype=np.int8)
        np.save(data_dir / "x.npy", x)
        np.save(data_dir / "x_len.npy", np.full(n, t, dtype=np.int16))
        np.save(data_dir / "c.npy", c)
        np.save(data_dir / "c_len.npy", np.full(n, c_len, dtype=np.int8))
        return data_dir

    def test_train_saves_and_resumes_with_scheduler(self):
        from handwriting import train as train_module

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._make_data(tmp)
            ckpt_dir = Path(tmp) / "ckpt"
            cfg = Config(
                **TINY,
                batch_size=2,
                grad_accum_steps=2,
                total_steps=20,
                lr_warmup_steps=10,
                checkpoint_every=10,
                log_every=10,
                checkpoint_dir=str(ckpt_dir),
                data_dir=str(data_dir),
                num_workers=0,
            )
            with mock.patch.object(train_module, "auto_device", return_value=torch.device("cpu")):
                train_module.train(cfg)

            self.assertTrue((ckpt_dir / "model-10.pt").exists())
            self.assertTrue((ckpt_dir / "model-20.pt").exists())
            self.assertTrue((ckpt_dir / "latest.pt").exists())
            ckpt = torch.load(ckpt_dir / "model-10.pt", weights_only=True)
            self.assertIn("scheduler", ckpt)
            self.assertEqual(ckpt["step"], 10)

            # Force resume from step 10 and run to step 20.
            torch.save(
                {"step": 10, "path": str(ckpt_dir / "model-10.pt")},
                ckpt_dir / "latest.pt",
            )
            with mock.patch.object(train_module, "auto_device", return_value=torch.device("cpu")):
                train_module.train(cfg)
            latest = torch.load(ckpt_dir / "latest.pt", weights_only=True)
            self.assertEqual(latest["step"], 20)

            # Changing total_steps on resume fails loudly instead of mis-stepping LR.
            other = Config(
                **TINY,
                batch_size=2,
                grad_accum_steps=2,
                total_steps=40,
                lr_warmup_steps=10,
                checkpoint_every=10,
                log_every=10,
                checkpoint_dir=str(ckpt_dir),
                data_dir=str(data_dir),
                num_workers=0,
            )
            with mock.patch.object(train_module, "auto_device", return_value=torch.device("cpu")):
                with self.assertRaises(ValueError):
                    train_module.train(other)


if __name__ == "__main__":
    unittest.main()
