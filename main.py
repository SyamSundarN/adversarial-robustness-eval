"""
Runs the experiments.

  python main.py baseline                       pretrained model: clean, FGSM, PGD-20
  python main.py train --method fgsm            Defense A, fast version (10 epochs, ~10 min on a T4)
  python main.py train --method pgd --epochs 30 Defense A, strong version (~1 hour on a T4)
  python main.py compare                        every model side by side (+ bar chart)
  python main.py filters                        Defense B at different strengths, naive vs BPDA (+ chart)
  python main.py demo                           one image: clean picture, noise, attacked picture

--n sets how many test images to use (default 1000, 10000 = the whole test set).
Tables and charts go to results/, trained models to checkpoints/.
"""
import argparse
import csv
import os
from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from attacks import make_attack, pgd
from common import (CHECKPOINTS, CLASSES, DEVICE, evaluate, get_test_loader, get_train_loader,
                    load_defended, load_resnet20, set_seed)
from defenses import FilteredModel, adversarial_training, bit_depth_filter, jpeg_filter

EPS = 8 / 255
os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


def save_table(rows, path):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    widths = [max(len(k), *(len(str(r[k])) for r in rows)) for k in keys]
    print("\n" + " | ".join(k.ljust(w) for k, w in zip(keys, widths)))
    for r in rows:
        print(" | ".join(str(r[k]).ljust(w) for k, w in zip(keys, widths)))
    print(f"\nsaved {path}")


def cmd_baseline(args):
    loader = get_test_loader(args.n)
    base = load_resnet20()
    row = {"model": "Baseline ResNet-20"}
    for name, col in [("none", "clean_%"), ("fgsm", "fgsm_%"), ("pgd", "pgd20_%")]:
        row[col] = round(evaluate(base, loader, attack=make_attack(name, EPS)), 1)
    save_table([row], "results/baseline.csv")


def cmd_train(args):
    tag, key = ("fast", "Defense A (fast)") if args.method == "fgsm" else ("pgd", "Defense A (PGD)")
    model = load_resnet20()  # start from the pretrained model, not from scratch
    log = adversarial_training(model, get_train_loader(), get_test_loader(500),
                               epochs=args.epochs, eps=EPS, method=args.method,
                               save_path=CHECKPOINTS[key])
    save_table(log, f"results/training_log_{tag}.csv")

    # how clean and robust accuracy moved over the epochs
    plt.figure(figsize=(6, 4))
    plt.plot([r["epoch"] for r in log], [r["clean_acc"] for r in log], "o-", label="clean")
    plt.plot([r["epoch"] for r in log], [r["pgd10_acc"] for r in log], "o-", label="under PGD-10")
    plt.xlabel("epoch")
    plt.ylabel("accuracy (%)")
    plt.title(f"Defense A ({tag}) during training")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/training_{tag}.png", dpi=150)
    print(f"saved results/training_{tag}.png")


def filter_row(name, base, filt, loader, fgsm_a, pgd_a):
    """A filter scored against the naive attacker (ignores it) and the BPDA attacker (plans around it)."""
    fm = FilteredModel(base, filt)
    return {"model": name,
            "clean_%": round(evaluate(fm, loader), 1),
            "fgsm_%": round(evaluate(fm, loader, fgsm_a, base), 1),
            "pgd20_%": round(evaluate(fm, loader, pgd_a, base), 1),
            "bpda_%": round(evaluate(fm, loader, pgd_a), 1)}


def cmd_compare(args):
    loader = get_test_loader(args.n)
    base = load_resnet20()
    fgsm_a, pgd_a = make_attack("fgsm", EPS), make_attack("pgd", EPS)
    rows = []

    for name, model in [("Baseline", base)] + load_defended():
        print(f"evaluating {name} ...", flush=True)
        rows.append({"model": name,
                     "clean_%": round(evaluate(model, loader), 1),
                     "fgsm_%": round(evaluate(model, loader, fgsm_a), 1),
                     "pgd20_%": round(evaluate(model, loader, pgd_a), 1),
                     "bpda_%": "-"})
    for name, filt in [("Defense B: JPEG q=75", partial(jpeg_filter, quality=75)),
                       ("Defense B: 4-bit", partial(bit_depth_filter, bits=4))]:
        print(f"evaluating {name} ...", flush=True)
        rows.append(filter_row(name, base, filt, loader, fgsm_a, pgd_a))
    save_table(rows, "results/compare.csv")

    # bar chart: clean, PGD (naive for filters), BPDA (filters only)
    xs = list(range(len(rows)))
    bars = [("clean", [r["clean_%"] for r in rows], -0.27),
            ("PGD-20 (naive for filters)", [r["pgd20_%"] for r in rows], 0.0),
            ("BPDA (filters only)", [r["bpda_%"] if r["bpda_%"] != "-" else float("nan") for r in rows], 0.27)]
    plt.figure(figsize=(10, 4.8))
    for label, vals, shift in bars:
        b = plt.bar([x + shift for x in xs], vals, 0.27, label=label)
        plt.bar_label(b, fmt="%.0f", fontsize=8, padding=2)
    plt.xticks(xs, [r["model"].replace(": ", ":\n") for r in rows], fontsize=8)
    plt.ylim(0, 105)
    plt.ylabel("accuracy (%)")
    plt.title(f"CIFAR-10, eps = 8/255, {args.n} test images")
    plt.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig("results/compare.png", dpi=150)
    print("saved results/compare.png")


def cmd_filters(args):
    loader = get_test_loader(args.n)
    base = load_resnet20()
    fgsm_a, pgd_a = make_attack("fgsm", EPS), make_attack("pgd", EPS)
    settings = [(f"JPEG q={q}", partial(jpeg_filter, quality=q)) for q in (90, 75, 50, 30)] + \
               [(f"{b}-bit", partial(bit_depth_filter, bits=b)) for b in (5, 4, 3)]
    rows = []
    for name, filt in settings:
        print(f"evaluating {name} ...", flush=True)
        rows.append(filter_row(name, base, filt, loader, fgsm_a, pgd_a))
    save_table(rows, "results/filters.csv")

    # stronger filter -> lower clean accuracy; the BPDA line shows whether it ever really helps
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, prefix, title in [(axes[0], "JPEG", "JPEG (lower quality = stronger)"),
                              (axes[1], "bit", "Bit depth (fewer bits = stronger)")]:
        part = [r for r in rows if prefix in r["model"]]
        labels = [r["model"] for r in part]
        for col, lab in [("clean_%", "clean"), ("pgd20_%", "naive attacker"), ("bpda_%", "BPDA attacker")]:
            ax.plot(labels, [r[col] for r in part], "o-", label=lab)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy (%)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/filters.png", dpi=150)
    print("saved results/filters.png")


def cmd_demo(args):
    ds = get_test_loader(10000, batch_size=1).dataset
    base = load_resnet20()
    defended = load_defended()
    adv_name, adv = defended[-1] if defended else (None, None)  # the strongest one we have
    jpeg = FilteredModel(base, partial(jpeg_filter, quality=75))

    def predict(model, img):
        with torch.no_grad():
            p = torch.softmax(model(img), 1)[0]
        return p.argmax().item(), f"{CLASSES[p.argmax()]} ({100 * p.max():.0f}%)"

    def story(i):
        torch.manual_seed(i)  # PGD starts from a random point; this makes each image's result repeatable
        x, y = ds[i]
        x, y = x.unsqueeze(0).to(DEVICE), torch.tensor([y], device=DEVICE)
        x_adv = pgd(base, x, y, EPS)
        # (step, model, prediction, should it be right?)
        steps = [("1. Normal", "Baseline", predict(base, x), True),
                 ("2. PGD attack", "Baseline", predict(base, x_adv), False)]
        if adv is not None:
            steps.append(("3. Defense A", adv_name, predict(adv, pgd(adv, x, y, EPS)), True))
        steps.append(("4. JPEG, naive", "Baseline + JPEG", predict(jpeg, x_adv), True))
        steps.append(("5. JPEG, BPDA", "Baseline + JPEG", predict(jpeg, pgd(jpeg, x, y, EPS)), False))
        ok = all((p[0] == y.item()) == right for _, _, p, right in steps)
        return x, y, x_adv, steps, ok

    # by default, show the first image where every step comes out the way we expect
    index = args.index
    if index < 0:
        index = next((i for i in range(300) if story(i)[4]), 0)
    x, y, x_adv, steps, _ = story(index)

    print(f"\ntest image #{index}, true label: {CLASSES[y.item()]}")
    for s, m, (_, text), _ in steps:
        print(f"  {s:16s} {m:18s} -> {text}")

    noise = (0.5 + (x_adv - x)[0] / (2 * EPS)).clamp(0, 1)  # grey = unchanged, blown up so you can see it
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.6))
    for a, img, title in zip(ax, [x[0], noise, x_adv[0]],
                             [f"original\n{steps[0][2][1]}", "noise (amplified)",
                              f"attacked\n{steps[1][2][1]}"]):
        a.imshow(img.permute(1, 2, 0).cpu().numpy())
        a.set_title(title, fontsize=10)
        a.axis("off")
    fig.suptitle(f"true label: {CLASSES[y.item()]}   |   eps = 8/255", fontsize=11)
    plt.tight_layout()
    out = f"results/demo_{index}.png"
    plt.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Group 8 - adversarial robustness")
    ap.add_argument("command", choices=["baseline", "train", "compare", "filters", "demo"])
    ap.add_argument("--n", type=int, default=1000, help="number of test images (10000 = all)")
    ap.add_argument("--method", choices=["fgsm", "pgd"], default="fgsm", help="adversarial training type")
    ap.add_argument("--epochs", type=int, default=10, help="adversarial training epochs")
    ap.add_argument("--index", type=int, default=-1, help="demo image (-1 = pick one automatically)")
    args = ap.parse_args()
    set_seed(0)
    {"baseline": cmd_baseline, "train": cmd_train, "compare": cmd_compare,
     "filters": cmd_filters, "demo": cmd_demo}[args.command](args)
