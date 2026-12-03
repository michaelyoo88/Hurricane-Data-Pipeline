"""Turn the # %% sources into notebooks (inlining common.py) in shared_models/."""
import sys, re
from pathlib import Path
import nbformat
SRC = Path(__file__).resolve().parent
DEST = SRC.parents[3] / "shared_models"
common = (SRC / "common.py").read_text()
for src, name in [("model1.py", "model1_fema_replica.ipynb"), ("model2.py", "model2_property_explainable.ipynb"),
                  ("model5.py", "model5_crop.ipynb"), ("model_k12.py", "group_model_K12_property_crop_people.ipynb"), ("proxy.py", "proxy_simple_estimates.ipynb")]:
    text = (SRC / src).read_text().replace("#INCLUDE common.py", "__COMMON__")
    text = text.replace("# %%\n__COMMON__", common)
    cells = []
    for chunk in re.split(r"^# %%", text, flags=re.M):
        if not chunk.strip():
            continue
        if chunk.startswith(" [markdown]"):
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n")[1:]).strip()
            cells.append(nbformat.v4.new_markdown_cell(body))
        else:
            cells.append(nbformat.v4.new_code_cell(chunk.strip("\n")))
    nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nbformat.write(nb, DEST / name)
    print("wrote", name, len(cells), "cells")
