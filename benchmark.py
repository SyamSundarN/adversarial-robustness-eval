"""
Checks that our numbers hold up.

  1. eps sweep:   make the attacker stronger step by step (2, 4, 8, 16 /255)
  2. AutoAttack:  four strong attacks together, the field's standard final check
  3. transfer:    attack the baseline, test those images on a defended model
                  (an attacker who doesn't have our model)
  4. C&W:         a different kind of attack. Instead of a fixed budget, it looks for
                  the smallest change that fools the model. A tougher model needs a
                  bigger change.

  python benchmark.py                     eps sweep on --n images, AutoAttack and C&W on fewer
  python benchmark.py --n 10000 --aa-n 1000 --cw-n 1000     the final run
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from attacks import pgd
from common import DEVICE, evaluate, get_test_loader, load_defended, load_resnet20, set_seed

EPS = 8 / 255
L2_BUDGET = 0.5  # the usual L2 budget for CIFAR-10


def pgd_at(eps):
    return lambda m, x, y: pgd(m, x, y, eps, 20)


def autoattack(model, loader):
    import torchattacks
    aa = torchattacks.AutoAttack(model, norm="Linf", eps=EPS, version="standard",
                                 n_classes=10, seed=0)
    return evaluate(model, loader, attack=lambda m, x, y: aa(x, y))


def cw(model, loader):
    """
    C&W (L2). For each image it searches for the smallest change that flips the answer.
    We report how often it fools the model (on images it got right), the typical size of the change it needed, and
    accuracy if the attacker is only allowed changes up to L2 = 0.5.
    """
    import torchattacks
    attack = torchattacks.CW(model, c=1, kappa=0, steps=100, lr=0.01)
    fooled, sizes, robust, right_before, total = 0, [], 0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        x_adv = attack(x, y)
        with torch.no_grad():
            ok_before = model(x).argmax(1) == y
            ok_after = model(x_adv).argmax(1) == y
        size = (x_adv - x).flatten(1).norm(dim=1)
        flipped = ok_before & ~ok_after  # only count images the model got right to begin with
        fooled += flipped.sum().item()
        sizes += size[flipped].tolist()
        robust += (ok_before & (ok_after | (size > L2_BUDGET))).sum().item()  # changes over the budget don't count
        right_before += ok_before.sum().item()
        total += y.numel()
    median = sorted(sizes)[len(sizes) // 2] if sizes else float("nan")
    return round(100 * fooled / max(right_before, 1), 1), round(median, 3), round(100 * robust / total, 1)


def show(rows, path):
    keys = list(rows[0].keys())
    print("\n" + " | ".join(keys))
    for r in rows:
        print(" | ".join(str(r.get(k, "-")) for k in keys))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}")


def safe(fn, what):
    """Run one measurement; if it fails, print why and keep going instead of losing everything."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        print(f"  {what} failed: {type(e).__name__}: {e}", flush=True)
        return "error"


def eps_sweep(models, n):
    print("eps sweep ...", flush=True)
    loader = get_test_loader(n, batch_size=250)
    sweep = []
    for e in [0, 2, 4, 8, 16]:
        r = {"eps_x255": e}
        for name, m in models:
            r[name] = round(evaluate(m, loader, None if e == 0 else pgd_at(e / 255)), 1)
        sweep.append(r)
        print(r, flush=True)
    show(sweep, "results/eps_sweep.csv")

    plt.figure(figsize=(6, 4))
    for name, _ in models:
        plt.plot([r["eps_x255"] for r in sweep], [r[name] for r in sweep], "o-", label=name)
    plt.xlabel("eps (x / 255)")
    plt.ylabel("accuracy under PGD-20 (%)")
    plt.title("Stronger attacker, lower accuracy")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/eps_sweep.png", dpi=150)
    print("saved results/eps_sweep.png")


def main(args):
    set_seed(0)
    os.makedirs("results", exist_ok=True)
    base = load_resnet20()
    models = [("Baseline", base)] + load_defended()

    # 1. eps sweep
    if not args.skip_sweep:
        eps_sweep(models, args.n)

    # 2. AutoAttack, 3. transfer, 4. C&W  (on a smaller set, these are slow)
    aa_loader = get_test_loader(args.aa_n, batch_size=100)
    cw_loader = get_test_loader(args.cw_n, batch_size=100)
    rows = []
    for name, m in models:
        print(f"{name}: PGD-20 ...", flush=True)
        row = {"model": name, "pgd20_%": round(evaluate(m, aa_loader, pgd_at(EPS)), 1)}
        print(f"{name}: AutoAttack ...", flush=True)
        aa = safe(lambda: autoattack(m, aa_loader), "AutoAttack")
        row["autoattack_%"] = round(aa, 1) if aa != "error" else aa
        row["transfer_%"] = "-" if m is base else round(
            evaluate(m, aa_loader, pgd_at(EPS), attack_model=base), 1)
        print(f"{name}: C&W ...", flush=True)
        res = safe(lambda: cw(m, cw_loader), "C&W")
        fooled, median, robust = res if res != "error" else ("error",) * 3
        row.update({"cw_fooled_%": fooled, "cw_median_L2": median, "cw_acc_at_L2_0.5_%": robust})
        rows.append(row)
        show(rows, "results/benchmark.csv")  # save after every model, so nothing is lost


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Group 8 - eps sweep, AutoAttack, transfer, C&W")
    ap.add_argument("--n", type=int, default=1000, help="test images for the eps sweep")
    ap.add_argument("--aa-n", type=int, default=500, help="test images for AutoAttack / transfer")
    ap.add_argument("--cw-n", type=int, default=500, help="test images for C&W")
    ap.add_argument("--skip-sweep", action="store_true", help="skip the eps sweep (if you already have it)")
    main(ap.parse_args())
