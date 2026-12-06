"""把一份 notebook 原始檔（.py）轉成 lab.ipynb（練習版）和 solution.ipynb（解答版）。

原始檔格式：
  # %% [markdown]     之後的行（去掉開頭的 "# "）是 markdown 格
  # %%                之後的行是程式碼格
  # >>> TODO(n): 說明  練習區開始
  #LAB 某行            只出現在練習版的行（去掉 "#LAB "）
  其他行               只出現在解答版
  # <<<               練習區結束

用法：python build_nb.py src.py outdir [--execute]
"""
import sys, os, re
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell


def split_cells(text):
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        m = re.match(r"^# %%( \[markdown\])?\s*$", line)
        if m:
            if kind is not None:
                cells.append((kind, buf))
            kind, buf = ("md" if m.group(1) else "code"), []
        elif kind is not None:
            buf.append(line)
    if kind is not None:
        cells.append((kind, buf))
    return cells


def render_code(lines, lab):
    out, in_todo = [], False
    for line in lines:
        s = line.lstrip()
        indent = line[: len(line) - len(s)]
        if s.startswith("# >>> "):
            in_todo = True
            out.append(indent + "# " + s[len("# >>> "):])
            continue
        if s.startswith("# <<<"):
            in_todo = False
            continue
        if in_todo:
            if s.startswith("#LAB"):
                if lab:
                    out.append(indent + s[len("#LAB "):] if s != "#LAB" else "")
            elif not lab:
                out.append(line)
        else:
            out.append(line)
    return "\n".join(out).strip("\n")


def render_md(lines):
    return "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines).strip("\n")


def build(src, lab):
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["colab"] = {"provenance": []}
    for kind, lines in split_cells(open(src, encoding="utf-8").read()):
        if kind == "md":
            nb.cells.append(new_markdown_cell(render_md(lines)))
        else:
            code = render_code(lines, lab)
            if code.strip():
                nb.cells.append(new_code_cell(code))
    return nb


if __name__ == "__main__":
    src, outdir = sys.argv[1], sys.argv[2]
    execute = "--execute" in sys.argv
    for name, lab in (("lab.ipynb", True), ("solution.ipynb", False)):
        nb = build(src, lab)
        if execute and not lab:
            from nbclient import NotebookClient
            NotebookClient(nb, timeout=1800, kernel_name="python3",
                           resources={"metadata": {"path": outdir}}).execute()
        nbformat.write(nb, os.path.join(outdir, name))
        print("wrote", os.path.join(outdir, name))
