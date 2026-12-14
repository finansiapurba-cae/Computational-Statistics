# Tiny helper to collect notebook cells from several part files
CELLS = []
def md(text): CELLS.append(("markdown", text.strip("\n")))
def code(text): CELLS.append(("code", text.strip("\n")))
