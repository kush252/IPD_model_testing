# =============================================================================
#  Cell 7 - the numbers Cell 5 did not measure, then get the model out
# =============================================================================
#  Paste as a NEW cell after Cell 6. Needs `router`, `QUESTIONS`, `DATA`, `OUT`
#  from Cell 5 still in memory. If the session was restarted, re-run Cells 3-5
#  first: training is only 120 s.
#
#  Three things, in order of how much they matter:
#    (A) per-axis minimal-pair accuracy  - the ungameable metric, baseline 0.609
#    (B) a confidence threshold fitted on HELD-OUT data, to replace the dead 0.72
#    (C) publish the checkpoint as a private Dataset, so it downloads over the CLI
# =============================================================================
import csv, json, collections, io

# ---------------------------------------------------------------------------
# (A) Per-axis accuracy on the minimal pairs.
#     Grouping replicated EXACTLY from research/dataset/eval_baseline.py:159-166
#     -- bucket by (axis, gold), then pool every row on an axis. An axis counts as
#     "fully correct" only if every row on it is right, which is the strict form.
#     Baseline (state arm): 0.609 pooled, 3 of 7 axes fully correct.
# ---------------------------------------------------------------------------
rows = list(csv.DictReader(open(f"{DATA}/cat_bench.csv", encoding="utf-8-sig")))
meta = {m["text"]: m for m in csv.DictReader(
    open(f"{DATA}/meta_bench.csv", encoding="utf-8-sig"))}

detail = []
for r in rows:
    a = router.predict(r["text"], QUESTIONS)["answers"]["label"]
    m = meta.get(r["text"], {})
    detail.append({
        "text": r["text"], "gold": r["label"], "pred": a["choice"],
        "conf": float(a.get("confidence", 1.0)),
        "test_type": m.get("test_type", "?"), "axis": m.get("axis", ""),
        "tool": m.get("tool", ""), "correct": r["label"] == a["choice"],
    })

axis_hits = collections.defaultdict(list)
for d in detail:
    if d["axis"]:
        axis_hits[d["axis"]].append(d["correct"])

print("=== per-axis minimal-pair accuracy ===")
print("   (baseline state arm: 0.609 pooled, 3/7 axes fully correct)\n")
pooled = [ok for v in axis_hits.values() for ok in v]
full = 0
for ax in sorted(axis_hits):
    v = axis_hits[ax]
    ok = sum(v)
    flag = "  FULLY CORRECT" if ok == len(v) else ""
    if ok == len(v):
        full += 1
    print(f"   {ax:<24} {ok:2d}/{len(v):2d} = {ok/len(v):.3f}{flag}")
print(f"\n   pooled                   {sum(pooled):3d}/{len(pooled):3d} = "
      f"{sum(pooled)/len(pooled):.3f}   <- baseline 0.609")
print(f"   axes fully correct       {full}/{len(axis_hits)}"
      f"          <- baseline 3/7")

# ---------------------------------------------------------------------------
# (B) A threshold fitted on held-out data.
#     Laya's own fit returned 0.313, but on the 104-item IN-SAMPLE calibration
#     slice. 257 held-out rows is a better basis. Sweep for the lowest threshold
#     whose accepted-slice error rate is <= target, and report what it costs in
#     coverage -- a threshold that accepts nothing is "accurate" and useless,
#     which is exactly how 0.72 failed.
# ---------------------------------------------------------------------------
print("\n=== threshold sweep on held-out bench (257 rows) ===")
print("   thresh  coverage      accepted-acc   err")
best = None
for t in [i / 100.0 for i in range(0, 100, 2)]:
    acc_rows = [d for d in detail if d["conf"] >= t]
    if not acc_rows:
        continue
    cov = len(acc_rows) / len(detail)
    a = sum(d["correct"] for d in acc_rows) / len(acc_rows)
    err = 1 - a
    if err <= 0.10 and best is None and cov >= 0.5:
        best = (t, cov, a)
    if abs(t * 100 % 10) < 1e-6:
        print(f"   {t:.2f}    {cov:.3f} ({len(acc_rows):3d})  {a:.3f}        {err:.3f}")
if best:
    print(f"\n   lowest threshold with <=10% error and >=50% coverage: "
          f"{best[0]:.2f}  (coverage {best[1]:.3f}, accepted acc {best[2]:.3f})")
    print(f"   -> this is the candidate for CONFIDENCE_THRESHOLD in brain.py")
else:
    print("\n   no threshold reaches <=10% error at >=50% coverage -- report that, "
          "do not quietly relax the target")
print(f"\n   for comparison: laya's in-sample fit = 0.313, shipped value = 0.72")
print(f"   at 0.72: coverage "
      f"{sum(1 for d in detail if d['conf'] >= 0.72)/len(detail):.3f}")

# ---------------------------------------------------------------------------
#     Every wrong row, so the MFT 0.82 can be diagnosed instead of guessed at.
#     MFT is the EASIEST slice; it being the weakest points at labelling
#     convention, not model capacity. Read these before blaming the model.
# ---------------------------------------------------------------------------
print("\n=== every error (%d rows) ===" % sum(1 for d in detail if not d["correct"]))
for d in sorted((x for x in detail if not x["correct"]),
                key=lambda x: (x["test_type"], x["gold"])):
    print(f"   [{d['test_type']:<8}] gold={d['gold']:<13} pred={d['pred']:<13} "
          f"conf={d['conf']:.2f}  tool={d['tool']:<22} {d['text'][:70]!r}")

with open("/kaggle/working/preds_bench_trained.csv", "w", newline="",
          encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["gold", "pred", "correct", "conf", "test_type", "axis", "tool",
                "text"])
    for d in detail:
        w.writerow([d["gold"], d["pred"], int(d["correct"]), round(d["conf"], 4),
                    d["test_type"], d["axis"], d["tool"], d["text"]])

summary_out = {
    "per_axis": {a: round(sum(v) / len(v), 4) for a, v in sorted(axis_hits.items())},
    "per_axis_pooled": round(sum(pooled) / len(pooled), 4),
    "axes_fully_correct": full,
    "axes_total": len(axis_hits),
    "threshold_candidate": best[0] if best else None,
    "laya_in_sample_threshold": 0.313,
    "coverage_at_072": round(
        sum(1 for d in detail if d["conf"] >= 0.72) / len(detail), 4),
}
with open("/kaggle/working/followup.json", "w", encoding="utf-8") as fh:
    json.dump(summary_out, fh, indent=1)
print("\nwrote /kaggle/working/preds_bench_trained.csv and followup.json")

# ---------------------------------------------------------------------------
# (C) Publish the checkpoint as a PRIVATE Kaggle Dataset.
#     Why this and not the Output tab: the browser download of a 1.5 GB blob keeps
#     failing, and `kaggle kernels output` 404s because the run was interactive
#     rather than committed. A Dataset downloads over the CLI, which is resumable
#     and does not involve the browser at all.
#
#     kagglehub is already authenticated inside a Kaggle session -- no token, no
#     secret, nothing pasted anywhere.
#
#     KEEP IT PRIVATE. The base checkpoint is Apache-2.0 but the training data is
#     yours and nothing here has been reviewed for release.
# ---------------------------------------------------------------------------
import shutil, os, kagglehub

# Upload OUT itself. An earlier version of this cell copytree'd it to a staging dir
# first, which meant 1.6 GB of model sitting in /kaggle/working twice for no reason.
# Put the two small eval artifacts inside the checkpoint dir instead -- they belong
# with it anyway, since they are the evidence for what it scores.
for f in ("preds_bench_trained.csv", "followup.json"):
    shutil.copy(os.path.join("/kaggle/working", f), OUT)

# If a previous interactive run left the zip behind, it is dead weight in the output.
if os.path.exists("/kaggle/working/laya-router-cat.zip"):
    os.remove("/kaggle/working/laya-router-cat.zip")
    print("removed the stale .zip")

size = sum(os.path.getsize(os.path.join(dp, f))
           for dp, _, fs in os.walk(OUT) for f in fs)
print("uploading %.2f GB from %s" % (size / 1e9, OUT))

kagglehub.dataset_upload(
    "kushhhhhh16/laya-router-cat",
    OUT,
    version_notes="5-class state-conditioned router head. laya 0.4.6, 4 epochs, "
                  "rlcd, 941 train rows. See followup.json for held-out scores.",
)
print("\nuploaded. then, on the laptop, no browser involved:")
print("  ./venv/Scripts/kaggle.exe datasets download "
      "kushhhhhh16/laya-router-cat -p models/ --unzip")
