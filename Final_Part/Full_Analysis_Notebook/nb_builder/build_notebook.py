import sys, json
sys.path.insert(0, ".")
import nbformat
from nbtools import CELLS
import p1_clean, p2_law, p3_drivers, p4_where, p5_rest  # each part appends its cells in order
nb = nbformat.v4.new_notebook()
nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src) for kind, src in CELLS]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = sys.argv[1] if len(sys.argv) > 1 else "../Full_Analysis_Journey.ipynb"
nbformat.write(nb, out)
print(len(nb.cells), "cells ->", out)
