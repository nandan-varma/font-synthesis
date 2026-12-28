import contextlib
import io
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main as main_module  # noqa: E402
import pdf as pdf_module  # noqa: E402
from scripts import prepare_data  # noqa: E402
from handwriting.draw import draw_svg  # noqa: E402


SAMPLE_XML = """<?xml version="1.0"?>
<Line>
<StrokeSet>
  <Stroke>
    <Point x="{x0}" y="100" time="0"/>
    <Point x="{x1}" y="102" time="1"/>
    <Point x="{x2}" y="104" time="2"/>
    <Point x="{x3}" y="106" time="3"/>
    <Point x="{x4}" y="108" time="4"/>
    <Point x="{x5}" y="110" time="5"/>
    <Point x="{x6}" y="112" time="6"/>
    <Point x="{x7}" y="114" time="7"/>
    <Point x="{x8}" y="116" time="8"/>
    <Point x="{x9}" y="118" time="9"/>
  </Stroke>
</StrokeSet>
</Line>
"""


class PrepareDataTest(unittest.TestCase):
    def test_parse_ascii_extracts_lines_after_csr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_text(
                "header\n%%%%%%%%%%%\nCSR:\nignored\nHello world\nSecond line\n",
                encoding="utf-8",
            )
            seqs = prepare_data._parse_ascii(str(path))
            self.assertEqual(len(seqs), 2)
            self.assertEqual(seqs[0].dtype, np.int8)
            self.assertEqual(seqs[0][:-1].tolist(), [prepare_data._alpha_to_num[c] for c in "Hello world"])
            self.assertEqual(int(seqs[0][-1]), 0)
            self.assertEqual(len(seqs[1]), len("Second line") + 1)

    def test_parse_ascii_truncates_long_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_text("CSR:\n\n" + "a" * 90 + "\n", encoding="utf-8")
            seqs = prepare_data._parse_ascii(str(path))
            self.assertEqual(len(seqs[0]), prepare_data.MAX_CHAR_LEN)

    def test_get_stroke_sequence_returns_normalized_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "line.xml"
            path.write_text(
                SAMPLE_XML.format(**{f"x{i}": 100 + i * 3 for i in range(10)}),
                encoding="utf-8",
            )
            strokes = prepare_data.get_stroke_sequence(str(path))
            self.assertIsNotNone(strokes)
            self.assertEqual(strokes.shape, (10, 3))
            self.assertEqual(strokes.dtype, np.float32)
            self.assertTrue(np.allclose(strokes[0], [0, 0, 1]))
            self.assertTrue(np.isfinite(strokes).all())
            self.assertEqual(strokes[-1, 2], 1)

    def test_get_stroke_sequence_missing_or_bad_file(self):
        self.assertIsNone(prepare_data.get_stroke_sequence("/nonexistent/file.xml"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.xml"
            path.write_text("<not xml", encoding="utf-8")
            self.assertIsNone(prepare_data.get_stroke_sequence(str(path)))

    def test_prepare_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ascii_dir = root / "model/data/raw/ascii/a01/a01-000"
            ls_dir = root / "model/data/raw/lineStrokes/a01/a01-000"
            ascii_dir.mkdir(parents=True)
            ls_dir.mkdir(parents=True)
            (ascii_dir / "a01-000w.txt").write_text(
                "header\n%%%%%%%%%%%\nCSR:\nignored\nhello\n", encoding="utf-8"
            )
            (ls_dir / "a01-000w-01.xml").write_text(
                SAMPLE_XML.format(**{f"x{i}": 100 + i * 3 for i in range(10)}),
                encoding="utf-8",
            )
            old_cwd = os.getcwd()
            os.chdir(root)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare_data.prepare()
            finally:
                os.chdir(old_cwd)
            x = np.load(root / "model/data/processed/x.npy")
            x_len = np.load(root / "model/data/processed/x_len.npy")
            c = np.load(root / "model/data/processed/c.npy")
            c_len = np.load(root / "model/data/processed/c_len.npy")
            self.assertEqual(x.shape, (1, prepare_data.MAX_STROKE_LEN, 3))
            self.assertEqual(int(x_len[0]), 10)
            self.assertEqual(int(c_len[0]), 6)
            self.assertEqual(
                c[0, :6].tolist(),
                [prepare_data._alpha_to_num[ch] for ch in "hello"] + [0],
            )

    def test_extract_rejects_path_traversal_and_extracts_regular_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = root / "payload.txt"
            payload.write_text("hi", encoding="utf-8")

            bad_tar = root / "bad.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tar:
                tar.add(payload, arcname="../evil.txt")
            with self.assertRaises(ValueError):
                prepare_data._extract(str(bad_tar), str(root / "out"))
            self.assertFalse((root / "evil.txt").exists())

            good_tar = root / "good.tar.gz"
            with tarfile.open(good_tar, "w:gz") as tar:
                tar.add(payload, arcname="sub/file.txt")
            self.assertTrue(prepare_data._extract(str(good_tar), str(root / "good_out")))
            self.assertTrue((root / "good_out/sub/file.txt").exists())


class PdfConversionTest(unittest.TestCase):
    def test_remove_start_line_only_strips_leading_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            svg = Path(tmp) / "in.svg"
            svg.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg">'
                '<path d="M0,0 M10,10 L20,20"/>'
                '<path d="M1,1 L2,2"/>'
                "</svg>",
                encoding="utf-8",
            )
            self.assertTrue(pdf_module.remove_start_line(str(svg)))
            root = ET.parse(svg).getroot()
            paths = [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "path"]
            self.assertEqual(paths[0].attrib["d"], "M10,10 L20,20")
            self.assertEqual(paths[1].attrib["d"], "M1,1 L2,2")
            self.assertFalse(pdf_module.remove_start_line(str(svg)))

    def test_pdf_cli_writes_pdf_without_mutating_svg(self):
        try:
            import svglib  # noqa: F401
            import reportlab  # noqa: F401
        except ImportError:
            self.skipTest("optional pdf dependencies not installed")
        with tempfile.TemporaryDirectory() as tmp:
            svg = Path(tmp) / "in.svg"
            out = Path(tmp) / "out.pdf"
            offsets = np.zeros((12, 3), dtype=np.float32)
            offsets[1:, 0] = 0.1
            offsets[1:, 1] = 0.05
            draw_svg([offsets], ["hello"], str(svg))
            before = svg.read_bytes()
            argv = ["pdf.py", str(svg), str(out), "--fix-paths"]
            with mock.patch.object(sys, "argv", argv):
                with contextlib.redirect_stdout(io.StringIO()):
                    pdf_module.main()
            self.assertEqual(svg.read_bytes(), before)
            self.assertTrue(out.exists())
            self.assertEqual(out.read_bytes()[:5], b"%PDF-")


class MainCliTest(unittest.TestCase):
    def test_main_cli_writes_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.svg"
            strokes = [np.zeros((5, 3), dtype=np.float32)]
            calls = {}

            def fake_generate(**kwargs):
                calls.update(kwargs)
                return strokes

            argv = ["main.py", "Hello", "--style", "2", "--bias", "0.7", "-o", str(out)]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                main_module, "generate", side_effect=fake_generate
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    main_module.main()
            self.assertEqual(calls["lines"], ["Hello"])
            self.assertEqual(calls["biases"], [0.7])
            self.assertEqual(calls["styles"], [2])
            self.assertTrue(out.exists())

    def test_main_cli_reads_stdin_and_rejects_empty_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.svg"
            argv = ["main.py", "-o", str(out)]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                sys, "stdin", io.StringIO("line one\nline two\n")
            ), mock.patch.object(
                main_module,
                "generate",
                return_value=[
                    np.zeros((5, 3), dtype=np.float32),
                    np.zeros((5, 3), dtype=np.float32),
                ],
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    main_module.main()
            self.assertTrue(out.exists())

            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                sys, "stdin", io.StringIO("   \n\n")
            ):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main_module.main()


if __name__ == "__main__":
    unittest.main()
