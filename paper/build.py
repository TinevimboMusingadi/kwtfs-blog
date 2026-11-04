"""Build paper/kwtfs.pdf: numbers.tex from the data, refs.tex from tools/refs.json, then pdflatex twice.

    python paper/build.py
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def latex_escape(s: str) -> str:
  for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
               ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
    s = s.replace(a, b)
  return s


def write_refs():
  refs = json.loads((ROOT / "tools" / "refs.json").read_text(encoding="utf-8"))
  tex = (HERE / "kwtfs.tex").read_text(encoding="utf-8")
  keys = []
  for group in re.findall(r"\\cite\{([^}]*)\}", tex):
    for k in (x.strip() for x in group.split(",")):
      if k not in refs:
        sys.exit(f"build: citation {k!r} not in tools/refs.json")
      if k not in keys:
        keys.append(k)
  items = "\n".join(f"\\bibitem{{{k}}} {latex_escape(refs[k]['text'])} \\url{{{refs[k]['url']}}}" for k in keys)
  (HERE / "refs.tex").write_text(f"\\begin{{thebibliography}}{{{len(keys)}}}\\small\n{items}\n\\end{{thebibliography}}\n",
                                 encoding="utf-8")
  return len(keys)


def main():
  subprocess.run([sys.executable, str(HERE / "make_numbers.py")], check=True)
  print(f"{write_refs()} references -> refs.tex")
  for _ in range(2):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "kwtfs.tex"], cwd=HERE,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
      sys.exit(r.stdout[-3000:])
  log = (HERE / "kwtfs.log").read_text(encoding="utf-8", errors="replace")
  warn = [l for l in log.splitlines() if "undefined" in l.lower() or "Overfull" in l]
  print("pdf built" + (f"; warnings:\n  " + "\n  ".join(warn[:15]) if warn else ", no warnings"))


if __name__ == "__main__":
  main()
