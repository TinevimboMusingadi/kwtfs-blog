"""Write paper/numbers.tex (LaTeX macros) from the posts' numbers files, so no number in the paper is typed.

    python paper/make_numbers.py      # reads data/numbers.json (4B) and data/v3/numbers.json (8B)
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODES = ("jev", "direct", "cot")
ARM = {"sft": "Sft", "e2": "Etwo", "e3b": "Ethreeb", "e7": "Eseven"}  # macro names cannot hold digits
GENRES = (("compare", "comparisons"), ("knowledge", "knowledge"), ("decision", "decisions"),
          ("rubric", "scoring rules"), ("arith", "arithmetic"), ("wordproblem", "word problems"))


def pct(x, d=1):
  return f"{100 * x:.{d}f}\\%"


def pts(x, d=1):
  return f"{100 * x:.{d}f}"


def ci(v):
  m, lo, hi = v
  return f"${100 * m:+.1f}$ [${100 * lo:+.1f}$, ${100 * hi:+.1f}$]"


def ciu(v):
  m, lo, hi = v
  return f"${m:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]"


def main():
  v2 = json.loads((ROOT / "data" / "numbers.json").read_text(encoding="utf-8"))
  v3 = json.loads((ROOT / "data" / "v3" / "numbers.json").read_text(encoding="utf-8"))
  res, lab, onp, lat, cur = v3["res"], v3["labels"], v3["onpolicy"], v3["latency"], v3["curves"]
  m = {}

  # ---- labels, 4B vs 8B
  m["Items"] = f"{lab['n_items']:,}"
  m["LabelChanged"] = pct(lab["changed"], 0)
  m["CotToJev"] = f"{lab['cot_to_jev']:,}"
  m["JevToCot"] = f"{lab['jev_to_cot']:,}"
  m["Stability"] = f"{lab['stability']:.3f}"
  m["Headroom"] = f"{lab['headroom']:.3f}"
  rows = []
  for g, name in GENRES:
    a = " / ".join(f"{100 * lab['share']['b4'][g][k]:.0f}" for k in MODES)
    b = " / ".join(f"{100 * lab['share']['b8'][g][k]:.0f}" for k in MODES)
    rows.append(f"{name} & {a} & {b} \\\\")
  rows.append("\\midrule")
  rows.append("mean accuracy & " + " / ".join(f"{lab['mean_p']['b4'][k]:.3f}" for k in MODES) + " & "
              + " / ".join(f"{lab['mean_p']['b8'][k]:.3f}" for k in MODES) + " \\\\")
  m["LabelRows"] = "\n".join(rows)

  # ---- stale labels
  m["OnpN"] = f"{onp['n']:,}"
  m["OnpChanged"] = pct(onp["changed"], 0)
  m["OnpAgree"] = f"{onp['agree']:.3f}"
  for k, name in (("jev", "Jev"), ("direct", "Direct"), ("cot", "Cot")):
    m[f"OnpBase{name}"] = f"{onp['mean_p']['base'][k]:.3f}"
    m[f"OnpSft{name}"] = f"{onp['mean_p']['sft'][k]:.3f}"

  # ---- main 8B table
  split_name = {"test": "test", "ood": "OOD", "ood_hard": "hard OOD"}
  rows = []
  for s in ("test", "ood", "ood_hard"):
    a, c = res[s]["arm"], res[s]["cmp"]
    rows.append(f"{split_name[s]} ({c['n_items']}) & {pct(a['sft']['acc_mean'])} & "
                f"{pct(a['e2']['acc_mean'])} $\\pm$ {pts(a['e2']['acc_sd'])} & "
                f"\\textbf{{{pct(a['e3b']['acc_mean'])}}} $\\pm$ {pts(a['e3b']['acc_sd'])} & "
                f"{pct(a['e3b']['cot_acc_mean'])} & {ci(c['paired_acc'])} & {ciu(c['paired_utility'])} \\\\")
  m["MainRows"] = "\n".join(rows)
  rows = []
  for s in ("test", "ood", "ood_hard"):
    a = res[s]["arm"]
    rows.append(f"{split_name[s]} & {a['sft']['tokens_mean']:.1f} & {a['e2']['tokens_mean']:.1f} & "
                f"{a['e3b']['tokens_mean']:.1f} & {a['e3b']['cot_tokens']:.1f} \\\\")
  m["TokenRows"] = "\n".join(rows)
  for s, name in (("test", "Test"), ("ood", "Ood"), ("ood_hard", "Hard")):
    a, c = res[s]["arm"], res[s]["cmp"]
    m[f"Ci{name}"] = ci(c["paired_acc"])
    m[f"Perm{name}"] = f"{c['perm_p_one_sided']:.2f}"
    for arm in ("sft", "e2", "e3b", "e7"):
      m[f"Acc{ARM[arm]}{name}"] = pct(a[arm]["acc_mean"])
      m[f"Tok{ARM[arm]}{name}"] = f"{a[arm]['tokens_mean']:.1f}"
      for k in MODES:
        m[f"Mix{ARM[arm]}{name}{k.capitalize()}"] = pct(a[arm]["mix"][k], 0)
    m[f"CotAccEthreeb{name}"] = pct(a["e3b"]["cot_acc_mean"])
    m[f"SdEtwo{name}"] = pts(a["e2"]["acc_sd"])
    m[f"SdEthreeb{name}"] = pts(a["e3b"]["acc_sd"])
  rows = []
  for arm, name in (("sft", "SFT"), ("e2", "E2 outcome only"), ("e3b", "E3b + regret"), ("e7", "E7 + on-policy labels")):
    cells = []
    for s in ("ood", "ood_hard"):
      a = res[s]["arm"][arm]
      cells.append(" / ".join(f"{100 * a['mix'][k]:.0f}" for k in MODES) + f" & {pct(a['acc_mean'])}")
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
  m["MixRows"] = "\n".join(rows)

  # ---- training curves
  for arm in ("e2", "e3b", "e7"):
    c = cur[arm]
    A = ARM[arm]
    m[f"Curve{A}Mid"] = pct(c["acc_61_90"])
    m[f"Curve{A}Late"] = pct(c["acc_121_150"])
    m[f"Curve{A}Cot"] = pct(c["cot_last30"], 0)

  # ---- latency (E3b seed 0, 160 test questions, one v6e chip)
  e = lat["e3b_s0"]
  m["LatFastAuto"] = f"{e['fast']['auto']['mean_s']:.2f}"
  m["LatFastCot"] = f"{e['fast']['cot']['mean_s']:.2f}"
  m["LatOldAuto"] = f"{e['old']['auto']['mean_s']:.2f}"
  m["LatOldCot"] = f"{e['old']['cot']['mean_s']:.2f}"
  m["LatFastJev"] = f"{e['fast']['auto']['per_mode_mean_s']['jev']:.2f}"
  m["LatOldJev"] = f"{e['old']['auto']['per_mode_mean_s']['jev']:.2f}"
  m["LatSaving"] = pct(lat["e3b_speedup_vs_cot"], 0)
  m["LatFastVsOld"] = f"{lat['e3b_fast_vs_old']:.1f}"
  m["LatJevSpeedup"] = f"{lat['jev_fast_vs_old']:.1f}"
  m["ParityMode"] = pct(e["parity"]["same_mode"], 0)
  m["ParityLetter"] = pct(e["parity"]["same_final_letter"])

  # ---- 4B (v2) five-seed comparison
  rows = []
  for s, name in (("test", "test"), ("ood", "OOD")):
    rows.append(f"{name} & {pct(v2[f'{s}_e2_mean'])} $\\pm$ {pts(v2[f'{s}_e2_sd'])} & "
                f"{pct(v2[f'{s}_e3b_mean'])} $\\pm$ {pts(v2[f'{s}_e3b_sd'])} & "
                f"{pct(v2[f'{s}_e3b_mean_cot_acc'])} & ${100 * v2[f'{s}_seed_diff']:+.1f}$ & {v2[f'{s}_seed_p']:.3f} \\\\")
  m["VtwoRows"] = "\n".join(rows)
  m["VtwoSftAcc"] = pct(v2["sft_auto_acc"])
  m["VtwoTokSaving"] = pct(v2["test_token_saving_vs_cot"], 0)
  m["VtwoSdRatio"] = f"{v2['test_seed_sd_ratio']:.0f}"

  bad = [k for k in m if not k.isalpha()]
  assert not bad, f"LaTeX macro names must be letters only: {bad}"
  out = ROOT / "paper" / "numbers.tex"
  out.write_text("% Generated by paper/make_numbers.py. Do not edit.\n"
                 + "".join(f"\\newcommand{{\\N{k}}}{{{v}}}\n" for k, v in m.items()), encoding="utf-8")
  print(f"{len(m)} macros -> {out}")


if __name__ == "__main__":
  main()
