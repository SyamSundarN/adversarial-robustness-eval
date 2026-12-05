"""
Collects every results/*.csv into results/SUMMARY.md and checks the four claims
the project makes. Run it last:  python summarize.py
"""
import csv
import os

R = "results"


def read(name):
    path = os.path.join(R, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def table(rows):
    keys = list(rows[0].keys())
    out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    out += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(out)


def main():
    baseline, compare = read("baseline.csv"), read("compare.csv")
    filters, sweep, bench = read("filters.csv"), read("eps_sweep.csv"), read("benchmark.csv")
    logs = {t: read(f"training_log_{t}.csv") for t in ("fast", "pgd")}

    lines = ["# Group 8 – Results summary", ""]
    for title, rows in [("Baseline", baseline), ("All models (eps = 8/255)", compare),
                        ("Defense B at different strengths", filters),
                        ("eps sweep (accuracy under PGD-20)", sweep),
                        ("AutoAttack, transfer and C&W", bench)]:
        if rows:
            lines += [f"## {title}", "", table(rows), ""]
    for tag, rows in logs.items():
        if rows:
            last, best = rows[-1], max(rows, key=lambda r: num(r["pgd10_acc"]))
            lines += [f"Training ({tag}): {len(rows)} epochs, {last['minutes']} min; best epoch "
                      f"{best['epoch']} with clean {best['clean_acc']}% and PGD-10 {best['pgd10_acc']}%.", ""]
            peak = num(best["pgd10_acc"])
            if peak >= 10 and num(last["pgd10_acc"]) <= 2:
                lines += [f"Note: the {tag} run hit **catastrophic overfitting**. Robust accuracy peaked at "
                          f"{peak}% (epoch {best['epoch']}) and fell to {last['pgd10_acc']}% by the end, while clean "
                          "accuracy kept rising. The saved model is the best epoch, not the last one.", ""]

    # ---- the four claims ----
    checks = []
    by = {r["model"]: r for r in compare} if compare else {}
    base_row = by.get("Baseline")
    defended = [r for name, r in by.items() if name.startswith("Defense A")]
    best_a = max(defended, key=lambda r: num(r["pgd20_%"])) if defended else None

    if base_row:
        b = num(base_row["pgd20_%"])
        checks.append(("1. The undefended model collapses under attack",
                       b <= 5, f"baseline {base_row['clean_%']}% clean -> {b}% under PGD-20 (pass if <= 5%)"))

    if best_a and bench:
        brow = {r["model"]: r for r in bench}.get(best_a["model"])
        p, aa = num(best_a["pgd20_%"]), num(brow["autoattack_%"]) if brow else None
        ok = p >= 25 and aa is not None and (num(brow["pgd20_%"]) - aa) <= 5
        cost = num(base_row["clean_%"]) - num(best_a["clean_%"]) if base_row else None
        checks.append(("2. Adversarial training gives real robustness",
                       ok, f"{best_a['model']}: {p}% under PGD-20, {aa}% under AutoAttack; "
                           f"costs {cost:.1f} points of clean accuracy "
                           "(pass if PGD >= 25% and AutoAttack within 5 points of PGD)"))

    jpeg = by.get("Defense B: JPEG q=75")
    if jpeg:
        naive, bpda = num(jpeg["pgd20_%"]), num(jpeg["bpda_%"])
        checks.append(("3. The JPEG filter only hides the weak spot",
                       naive - bpda >= 20 and bpda <= 15,
                       f"naive attacker {naive}% vs BPDA attacker {bpda}% "
                       "(pass if the gap is >= 20 points and BPDA <= 15%)"))

    if sweep and len(sweep[0]) > 2:
        names = [k for k in sweep[0] if k != "eps_x255"]
        falls = all(all(num(sweep[i][n]) >= num(sweep[i + 1][n]) for i in range(len(sweep) - 1)) for n in names)
        strongest = [n for n in names if n != "Baseline"][-1]
        above = all(num(r[strongest]) >= num(r["Baseline"]) for r in sweep[1:])
        checks.append(("4. Stronger attackers hurt every model, the defended one less",
                       falls and above, f"every curve falls as eps grows: {falls}; "
                                        f"{strongest} stays above the baseline for eps > 0: {above}"))

    if checks:
        lines += ["## Do the claims hold?", ""]
        lines += [f"- {'PASS' if ok else 'FAIL'} – **{title}**: {detail}" for title, ok, detail in checks]
        passed = sum(ok for _, ok, _ in checks)
        lines += ["", f"**{passed} of {len(checks)} claims hold.**"]
        missing = 4 - len(checks)
        if missing:
            lines.append(f"({missing} claim(s) could not be checked yet: some results files are missing.)")

    with open(os.path.join(R, "SUMMARY.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {R}/SUMMARY.md")


if __name__ == "__main__":
    main()
