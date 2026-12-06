"""Execute a weather analysis notebook and export a portable HTML document."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main() -> None:
    """Execute the notebook and create a new, non-overwriting HTML report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    notebook = nbformat.read(args.notebook, as_version=4)
    NotebookClient(
        notebook, timeout=None, resources={"metadata": {"path": str(Path.cwd())}}
    ).execute()
    fragment, _ = HTMLExporter(template_name="basic").from_notebook_node(notebook)
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>BC ERA5 weather resource analysis</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1200px;margin:auto;"
        "padding:1rem;line-height:1.5}pre{overflow:auto;background:#f4f4f4;padding:1rem}"
        "table{border-collapse:collapse;display:block;overflow:auto}"
        "th,td{border:1px solid #ccc;padding:.3rem}.output{overflow:auto}"
        ".input{display:none}</style></head><body>"
        f"{fragment}</body></html>"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(document)
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
