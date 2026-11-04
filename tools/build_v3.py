"""Build the data and figures for the v3 (Qwen3-8B) post from the saved experiment outputs.

    python tools/build_v3.py --src ../kwtfs-public

Reads (all under --src):
  data/kwtfs/labelled.jsonl, labelled_8b.jsonl   per-question mode labels, 4B and 8B
  data/kwtfs/labels_8b.json                      8B label-quality gates
  data/kwtfs/v3rl_e7/rl.jsonl                    RL prompts with base and on-policy (post-SFT) labels
  runs/v3_results.json                           sealed-test results (scripts/v3_results.py)
  runs/v3-steplogs/curves_v3.json                GRPO training curves, seed 0 / 1 of each arm
  runs/v3-latency-8b/<model>/latency*.json       batch-1 latency, old runtime and fast path
Writes data/v3/numbers.json and img/v3-*-{light,dark}.png.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
GENRES = ["compare", "knowledge", "decision", "rubric", "arith", "wordproblem"]
GENRE_NAME = {"compare": "comparisons", "knowledge": "knowledge", "decision": "decisions",
              "rubric": "scoring rules", "arith": "arithmetic", "wordproblem": "word problems"}
MODES = ["jev", "direct", "cot"]
SPLITS = ["test", "ood", "ood_hard"]
SPLIT_NAME = {"test": "test (in-distribution)", "ood": "OOD", "ood_hard": "hard OOD"}

# The post's palette (style.css), light and dark.
THEMES = {
    "light": dict(bg="#ffffff", ink="#0b0b0b", ink2="#52514e", ink3="#8a8984", grid="#ecebe6",
                  jev="#1baf7a", direct="#eda100", cot="#4a3aa7", regret="#2a78d6", outcome="#eb6834",
                  base="#8a8984", onpol="#1baf7a"),
    "dark": dict(bg="#1d1d1c", ink="#f3f2ee", ink2="#c3c2b7", ink3="#8f8e86", grid="#2a2a27",
                 jev="#199e70", direct="#c98500", cot="#9085e9", regret="#3987e5", outcome="#d95926",
                 base="#8f8e86", onpol="#199e70"),
}


def jsonl(path):
  with open(path, encoding="utf-8") as handle:
    return [json.loads(line) for line in handle]


def lab(x):
  return x if isinstance(x, dict) else ast.literal_eval(x)


# ---------------------------------------------------------------- numbers

def mean_mode(labels):
  """Mean accuracy per mode over the given labels (a mode is only scored where it exists)."""
  tot, n = collections.Counter(), collections.Counter()
  for x in labels:
    for m, p in x["p"].items():
      tot[m] += p
      n[m] += 1
  return {m: tot[m] / n[m] for m in n}

def label_numbers(src):
  l4 = {r["id"]: r for r in jsonl(src / "data/kwtfs/labelled.jsonl")}
  l8 = {r["id"]: r for r in jsonl(src / "data/kwtfs/labelled_8b.jsonl")}
  ids = sorted(set(l4) & set(l8))
  share = {}
  for size, table in (("b4", l4), ("b8", l8)):
    cnt = collections.defaultdict(collections.Counter)
    for i in ids:
      cnt[table[i]["genre"]][lab(table[i]["label"])["suggested"]] += 1
    share[size] = {g: {m: cnt[g][m] / sum(cnt[g].values()) for m in MODES} for g in GENRES}
  mean_p = {size: {m: mean_mode(lab(t[i]["label"]) for i in ids if m in lab(l4[i]["label"])["p"]
                                and m in lab(l8[i]["label"])["p"])[m] for m in MODES}
            for size, t in (("b4", l4), ("b8", l8))}
  moved = [(lab(l4[i]["label"])["suggested"], lab(l8[i]["label"])["suggested"]) for i in ids]
  gates = json.loads((src / "data/kwtfs/labels_8b.json").read_text(encoding="utf-8"))["gates"]
  return {"n_items": len(ids), "share": share, "mean_p": mean_p,
          "changed": sum(a != b for a, b in moved) / len(moved),
          "cot_to_jev": sum(a == "cot" and b == "jev" for a, b in moved),
          "jev_to_cot": sum(a == "jev" and b == "cot" for a, b in moved),
          "stability": gates["stability"], "headroom": gates["headroom"]}


def onpolicy_numbers(src):
  rows = jsonl(src / "data/kwtfs/v3rl_e7/rl.jsonl")
  base = [lab(r["label"]) for r in rows]
  onp = [lab(r["label_onpolicy"]) for r in rows]
  agree = sum(a["suggested"] == b["suggested"] for a, b in zip(base, onp)) / len(rows)
  both = [i for i in range(len(rows))]
  mean_p = {k: {m: mean_mode(xs[i] for i in both if m in base[i]["p"] and m in onp[i]["p"])[m] for m in MODES}
            for k, xs in (("base", base), ("sft", onp))}
  return {"n": len(rows), "agree": agree, "changed": 1 - agree, "mean_p": mean_p}


def result_numbers(src):
  res = json.loads((src / "runs/v3_results.json").read_text(encoding="utf-8"))
  out = {}
  for split in SPLITS:
    r = res[split]
    arms = {}
    for arm, s in r["per_arm"].items():
      names = s["models"]
      mix = {m: sum(r["per_model"][n]["auto"]["mix"][m] for n in names) / len(names) for m in MODES}
      arms[arm] = dict(s, mix=mix, n_seeds=len(names),
                       seeds=[r["per_model"][n]["auto"]["acc"] for n in sorted(names)],
                       cot_tokens=sum(r["per_model"][n]["cot"]["tokens"] for n in names) / len(names))
    out[split] = {"arm": arms, "cmp": r["e3b_vs_e2"]}
  return out


def curve_numbers(src):
  curves = json.loads((src / "runs/v3-steplogs/curves_v3.json").read_text(encoding="utf-8"))
  win = lambda xs, a, b: sum(xs[a:b]) / len(xs[a:b])
  out = {}
  for run, steps in curves.items():
    acc = [s["correct"] for s in steps]
    cot = [s["mode_cot"] for s in steps]
    out[run.split("-")[0]] = {"acc_1_30": win(acc, 0, 30), "acc_61_90": win(acc, 60, 90),
                              "acc_121_150": win(acc, 120, 150), "cot_last30": win(cot, 120, 150)}
  return curves, out


def latency_numbers(src):
  out = {}
  for model in ("sft", "e3b_s0", "e7_s1"):
    d = src / "runs/v3-latency-8b" / model
    old = json.loads((d / "latency.json").read_text(encoding="utf-8"))
    fast = json.loads((d / "latency_fast.json").read_text(encoding="utf-8"))
    out[model] = {"old": old, "fast": fast["latency"], "parity": fast["parity_auto"]}
  e = out["e3b_s0"]
  out["e3b_speedup_vs_cot"] = 1 - e["fast"]["auto"]["mean_s"] / e["fast"]["cot"]["mean_s"]
  out["e3b_fast_vs_old"] = e["old"]["auto"]["mean_s"] / e["fast"]["auto"]["mean_s"]
  out["jev_fast_vs_old"] = e["old"]["auto"]["per_mode_mean_s"]["jev"] / e["fast"]["auto"]["per_mode_mean_s"]["jev"]
  return out


# ---------------------------------------------------------------- figures

def style(ax, c):
  ax.set_facecolor(c["bg"])
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color(c["grid"])
  ax.tick_params(colors=c["ink2"], labelsize=9, length=0)
  ax.yaxis.grid(True, color=c["grid"], linewidth=0.8)
  ax.set_axisbelow(True)


def save(fig, name, theme):
  out = ROOT / "img" / f"v3-{name}-{theme}.png"
  fig.savefig(out, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
  plt.close(fig)


def fig_seeds(res, theme):
  """Auto-mode accuracy per seed, E2 vs E3b, with forced reasoning as a reference line."""
  c = THEMES[theme]
  fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), facecolor=c["bg"])
  for ax, split in zip(axes, SPLITS):
    style(ax, c)
    arms = res[split]["arm"]
    for x, arm, col, name in ((0, "e2", c["outcome"], "outcome only (E2)"), (1, "e3b", c["regret"], "+ regret (E3b)")):
      seeds = arms[arm]["seeds"]
      ax.scatter([x + d for d in (-0.08, 0, 0.08)][:len(seeds)], seeds, s=42, color=col, zorder=3,
                 edgecolor=c["bg"], linewidth=1.5, label=name)
      ax.plot([x - 0.22, x + 0.22], [arms[arm]["acc_mean"]] * 2, color=col, linewidth=2)
    cot = arms["e3b"]["cot_acc_mean"]
    ax.axhline(cot, color=c["ink3"], linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1.45, cot, "always reason", color=c["ink3"], fontsize=8, va="bottom", ha="right")
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1], ["outcome\nonly", "+ regret"], color=c["ink2"])
    lo = min(arms["e2"]["seeds"] + arms["e3b"]["seeds"] + [cot])
    hi = max(arms["e2"]["seeds"] + arms["e3b"]["seeds"] + [cot])
    pad = (hi - lo) * 0.25 + 0.01
    ax.set_ylim(lo - pad, hi + pad)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(SPLIT_NAME[split], color=c["ink"], fontsize=10, loc="left")
  axes[0].set_ylabel("accuracy, model chooses mode", color=c["ink2"], fontsize=9)
  fig.tight_layout()
  save(fig, "seeds", theme)


def fig_mix(res, theme):
  """Mode mix on the hard OOD split: who learned to reason more."""
  c = THEMES[theme]
  rows = [("SFT", "sft"), ("outcome only (E2)", "e2"), ("+ regret (E3b)", "e3b"), ("+ on-policy labels (E7)", "e7")]
  arms = res["ood_hard"]["arm"]
  fig, ax = plt.subplots(figsize=(8, 2.5), facecolor=c["bg"])
  style(ax, c)
  ax.yaxis.grid(False)
  ax.xaxis.grid(True, color=c["grid"], linewidth=0.8)
  names = {"jev": "one-step decision", "direct": "direct answer", "cot": "reason first"}
  for y, (label, arm) in enumerate(reversed(rows)):
    left = 0
    for m in MODES:
      w = arms[arm]["mix"][m]
      ax.barh(y, w, left=left, height=0.62, color=c[m], edgecolor=c["bg"], linewidth=2,
              label=names[m] if y == 0 else None)
      if w > 0.08:
        ax.text(left + w / 2, y, f"{100 * w:.0f}%", ha="center", va="center", fontsize=8,
                color="#ffffff" if m != "direct" else "#16161a")
      left += w
    ax.text(1.01, y, f"acc {100 * arms[arm]['acc_mean']:.1f}%", va="center", fontsize=8.5, color=c["ink2"])
  ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], color=c["ink"])
  ax.set_xlim(0, 1)
  ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
  leg = ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=8.5)
  for t in leg.get_texts():
    t.set_color(c["ink2"])
  fig.tight_layout()
  save(fig, "mix", theme)


def fig_curves(curves, theme):
  """Training accuracy (20-step moving average) for the first seed of each arm."""
  c = THEMES[theme]
  fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.0), facecolor=c["bg"])
  spec = (("e2-s0", c["outcome"], "outcome only"), ("e3b-s0", c["regret"], "+ regret"),
          ("e7-s1", c["onpol"], "+ on-policy labels"))
  for ax, key, title in ((a1, "correct", "rollout accuracy"), (a2, "mode_cot", "share of rollouts that reason")):
    style(ax, c)
    for run, col, name in spec:
      xs = [s[key] for s in curves[run]]
      k = 20
      sm = [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]
      ax.plot(range(1, len(sm) + 1), sm, color=col, linewidth=2, label=name)
      ax.text(len(sm) + 2, sm[-1], name, color=col, fontsize=8, va="center")
    ax.set_xlim(1, 205)
    ax.set_xticks([1, 50, 100, 150])
    ax.set_xlabel("GRPO step", color=c["ink2"], fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(title, color=c["ink"], fontsize=10, loc="left")
  fig.tight_layout()
  save(fig, "curves", theme)


def fig_latency(lat, theme):
  """Mean batch-1 latency, E3b: old runtime vs fast path, routing vs always-reason."""
  c = THEMES[theme]
  e = lat["e3b_s0"]
  bars = [("model chooses\n(old runtime)", e["old"]["auto"]["mean_s"], c["base"]),
          ("always reason\n(old runtime)", e["old"]["cot"]["mean_s"], c["base"]),
          ("model chooses\n(fast path)", e["fast"]["auto"]["mean_s"], c["regret"]),
          ("always reason\n(fast path)", e["fast"]["cot"]["mean_s"], c["cot"])]
  fig, ax = plt.subplots(figsize=(7, 2.8), facecolor=c["bg"])
  style(ax, c)
  for i, (name, v, col) in enumerate(bars):
    ax.bar(i, v, width=0.55, color=col)
    ax.text(i, v + 0.03, f"{v:.2f} s", ha="center", va="bottom", fontsize=9, color=c["ink"])
  ax.set_xticks(range(len(bars)), [b[0] for b in bars], color=c["ink2"], fontsize=8.5)
  ax.set_ylabel("seconds per question", color=c["ink2"], fontsize=9)
  ax.set_ylim(0, max(b[1] for b in bars) * 1.18)
  fig.tight_layout()
  save(fig, "latency", theme)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True, help="the kwtfs-public checkout with data/ and runs/")
  src = pathlib.Path(ap.parse_args().src)
  curves, curve_nums = curve_numbers(src)
  numbers = {"labels": label_numbers(src), "onpolicy": onpolicy_numbers(src), "res": result_numbers(src),
             "curves": curve_nums, "latency": latency_numbers(src)}
  out = ROOT / "data" / "v3"
  out.mkdir(parents=True, exist_ok=True)
  (out / "numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
  for theme in THEMES:
    fig_seeds(numbers["res"], theme)
    fig_mix(numbers["res"], theme)
    fig_curves(curves, theme)
    fig_latency(numbers["latency"], theme)
  print(f"data/v3/numbers.json and {4 * len(THEMES)} figures written")


if __name__ == "__main__":
  main()
