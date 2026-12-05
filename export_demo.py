"""
Builds the demo website: a static page (site/index.html + images) showing real
test images, the attack noise, and what each model predicts.

  python export_demo.py            12 images -> site/
  open site/index.html, or push the site/ folder to GitHub Pages
"""
import argparse
import json
import os
from functools import partial

import torch
from PIL import Image

from attacks import pgd
from common import CLASSES, DEVICE, get_test_loader, load_defended, load_resnet20, set_seed
from defenses import FilteredModel, jpeg_filter

EPS = 8 / 255


def save_png(t, path, scale=4):
    arr = (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    Image.fromarray(arr).resize((32 * scale, 32 * scale), Image.NEAREST).save(path)


def predict(model, x):
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0]
    return {"label": CLASSES[p.argmax()], "conf": round(100 * p.max().item())}


def main(args):
    set_seed(0)
    os.makedirs("site/img", exist_ok=True)
    ds = get_test_loader(10000, batch_size=1).dataset
    base = load_resnet20()
    defended = load_defended()
    jpeg = FilteredModel(base, partial(jpeg_filter, quality=75))

    items, i = [], 0
    while len(items) < args.count and i < 2000:
        x, y = ds[i]
        x, y = x.unsqueeze(0).to(DEVICE), torch.tensor([y], device=DEVICE)
        i += 1
        if predict(base, x)["label"] != CLASSES[y.item()]:
            continue  # only show images the model gets right to begin with
        x_adv = pgd(base, x, y, EPS)
        k = len(items)
        save_png(x[0], f"site/img/{k}_clean.png")
        save_png(x_adv[0], f"site/img/{k}_attacked.png")
        save_png((0.5 + (x_adv - x)[0] / (2 * EPS)), f"site/img/{k}_noise.png")
        rows = [{"model": "Baseline", "setting": "normal image", **predict(base, x)},
                {"model": "Baseline", "setting": "PGD attack", **predict(base, x_adv)}]
        for name, m in defended:
            rows.append({"model": name, "setting": "PGD attack on this model",
                         **predict(m, pgd(m, x, y, EPS))})
        rows.append({"model": "Baseline + JPEG", "setting": "attacker ignores the filter", **predict(jpeg, x_adv)})
        rows.append({"model": "Baseline + JPEG", "setting": "attacker plans around it (BPDA)",
                     **predict(jpeg, pgd(jpeg, x, y, EPS))})
        for r in rows:
            r["correct"] = r["label"] == CLASSES[y.item()]
        items.append({"id": k, "truth": CLASSES[y.item()], "rows": rows})
        print(f"image {k + 1}/{args.count} done", flush=True)

    html = PAGE.replace("__DATA__", json.dumps(items))
    with open("site/index.html", "w") as f:
        f.write(html)
    print("saved site/index.html")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Adversarial Robustness Demo</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1d2433; --muted:#5d6678; --ok:#1f7a4d; --bad:#b3261e; --line:#e3e6eb; }
  @media (prefers-color-scheme: dark) { :root { --bg:#14171c; --card:#1d2128; --ink:#e8eaee; --muted:#9aa3b2; --ok:#5cc28c; --bad:#ff7b72; --line:#2c323b; } }
  body { margin:0; font:15px/1.5 system-ui, sans-serif; background:var(--bg); color:var(--ink); }
  header { max-width:980px; margin:0 auto; padding:32px 16px 8px; }
  h1 { margin:0 0 6px; font-size:26px; }
  header p { margin:0; color:var(--muted); max-width:720px; }
  main { max-width:980px; margin:0 auto; padding:16px; display:grid; gap:16px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px;
          display:grid; grid-template-columns:auto 1fr; gap:20px; }
  .imgs { display:flex; gap:10px; }
  .imgs figure { margin:0; text-align:center; font-size:12px; color:var(--muted); }
  .imgs img { width:112px; height:112px; image-rendering:pixelated; border-radius:6px; display:block; margin-bottom:4px; }
  table { width:100%; border-collapse:collapse; font-size:14px; }
  td { padding:5px 6px; border-bottom:1px solid var(--line); }
  td.pred { font-weight:600; white-space:nowrap; }
  .ok { color:var(--ok); } .bad { color:var(--bad); }
  .truth { font-size:13px; color:var(--muted); margin-bottom:6px; }
  @media (max-width:720px) { .card { grid-template-columns:1fr; } .imgs img { width:92px; height:92px; } }
</style></head>
<body>
<header>
  <h1>Invisible noise, wrong answers</h1>
  <p>Real CIFAR-10 test images. The attacked image differs from the original by at most 8/255 per pixel.
  Green means the model got it right, red means it was fooled.</p>
</header>
<main id="list"></main>
<script>
const items = __DATA__;
const list = document.getElementById('list');
for (const it of items) {
  const rows = it.rows.map(r => `<tr><td>${r.model}</td><td>${r.setting}</td>
    <td class="pred ${r.correct ? 'ok' : 'bad'}">${r.label} (${r.conf}%)</td></tr>`).join('');
  list.insertAdjacentHTML('beforeend', `<section class="card">
    <div class="imgs">
      <figure><img src="img/${it.id}_clean.png" alt="original">original</figure>
      <figure><img src="img/${it.id}_noise.png" alt="noise">noise (amplified)</figure>
      <figure><img src="img/${it.id}_attacked.png" alt="attacked">attacked</figure>
    </div>
    <div><div class="truth">True label: <b>${it.truth}</b></div><table>${rows}</table></div>
  </section>`);
}
</script>
</body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Group 8 - build the demo website")
    ap.add_argument("--count", type=int, default=12, help="number of images on the page")
    main(ap.parse_args())
