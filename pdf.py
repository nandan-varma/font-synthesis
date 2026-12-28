import argparse
import shutil
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET


def remove_start_line(svg_path):
    tree = ET.parse(svg_path)
    root = tree.getroot()
    changed = False
    for path in root.iter():
        if path.tag.rsplit("}", 1)[-1] != "path":
            continue
        d = path.get("d")
        if d and d.startswith("M0,0 "):
            path.set("d", d[len("M0,0 "):])
            changed = True
    tree.write(svg_path)
    return changed


def main():
    parser = argparse.ArgumentParser(description="Convert SVG to PDF")
    parser.add_argument("input", help="Input SVG file")
    parser.add_argument("output", help="Output PDF file")
    parser.add_argument("--fix-paths", action="store_true", help="Strip leading move command from each path")
    args = parser.parse_args()

    try:
        from svglib.svglib import svg2rlg
        from reportlab.graphics import renderPDF
    except ImportError as exc:
        raise SystemExit(
            "pdf.py requires optional dependencies; install with: "
            "pip install -e '.[pdf]'"
        ) from exc

    if args.fix_paths:
        with tempfile.TemporaryDirectory() as tmp:
            fixed_svg = Path(tmp) / "input.svg"
            shutil.copyfile(args.input, fixed_svg)
            remove_start_line(fixed_svg)
            drawing = svg2rlg(str(fixed_svg))
    else:
        drawing = svg2rlg(args.input)

    if drawing is None:
        raise SystemExit(f"Could not parse SVG: {args.input}")
    renderPDF.drawToFile(drawing, args.output)
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
