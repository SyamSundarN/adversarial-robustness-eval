# Adversarial Robustness Evaluation and Defenses for a Pretrained Model

EECS 4720/5720 Fundamentals of Cybersecurity, University of Toledo, Fall 2026 · **Group 8**
Syam Sundar Nallamekala · Uma Maram · Sushmitha Devi Saripalli · Hemasri Yarlagadda

We attack a pretrained CIFAR-10 image classifier, build two defenses, attack each defense with an
attacker who knows about it, and benchmark everything against the undefended baseline.

**Main finding:** an invisible change (ε = 8/255) takes the model from 92.6% to 0%. PGD adversarial
training is the only defense that holds (40.4% under PGD, 37.8% under AutoAttack). The JPEG filter
looks strong (49.4%) but falls to 1.5% under the BPDA attack, which makes it a case of gradient masking.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyamSundarN/adversarial-robustness-eval/blob/main/notebooks/Group8_Full_Run.ipynb)

## Results (all 10,000 test images, ε = 8/255)

| Model | Normal | FGSM | PGD-20 | BPDA |
|---|---|---|---|---|
| Baseline ResNet-20 | 92.6% | 14.9% | 0.0% | – |
| Defense A: fast FGSM training | 60.1% | 27.9% | 15.4% | – |
| **Defense A: PGD training** | **70.6%** | **44.3%** | **40.4%** | – |
| Defense B: JPEG q = 75 | 81.1% | 37.5% | 49.4% | 1.5% |
| Defense B: 4-bit depth | 89.3% | 16.3% | 0.0% | 0.0% |

Robustness checks (1,000 test images):

| Model | PGD-20 | AutoAttack | Transfer attack |
|---|---|---|---|
| Baseline | 0.0% | 0.0% | – |
| Fast FGSM training | 15.6% | 12.1% | 58.1% |
| PGD training | 40.8% | 37.8% | 69.6% |

All four project claims pass. The full tables (filter strengths, ε sweep, training logs) are in
[`results/SUMMARY.md`](results/SUMMARY.md).

<p>
<img src="results/compare.png" width="49%">
<img src="results/eps_sweep.png" width="49%">
</p>

## Setup

| Item | Choice |
|---|---|
| Dataset | CIFAR-10 test set (Hugging Face mirror `uoft-cs/cifar10`) |
| Model | Pretrained ResNet-20 (`chenyaofo/pytorch-cifar-models`), 92.6% accurate |
| Threat model | White-box, untargeted, L∞, ε = 8/255 (sweep: 2, 4, 8, 16 /255) |
| Attacks | FGSM, PGD-20 (random start), AutoAttack, transfer attack |
| Defense A | Adversarial training: fast FGSM with random start (10 epochs) and PGD-7 (30 epochs) |
| Defense B | JPEG (quality 90/75/50/30) and bit-depth (5/4/3 bit) filters, attacked naively and with BPDA |
| Compute | Google Colab, T4 GPU |

## Repository layout

```
common.py        data loading, pretrained model, the one scoring function used for every number
attacks.py       FGSM and PGD (pixels in [0, 1], never more than eps per pixel)
defenses.py      Defense A (adversarial training) and Defense B (JPEG / bit-depth filters + BPDA)
main.py          baseline | train | compare | filters | demo
benchmark.py     eps sweep, AutoAttack, transfer attack, C&W
summarize.py     collects results/*.csv into results/SUMMARY.md and checks the four claims
export_demo.py   builds the demo website in site/
notebooks/       Group8_Full_Run.ipynb: runs everything on Colab
results/         every CSV and chart from our final run
site/            demo website: real test images before and after the attack (open site/index.html)
slides/          final presentation (.pptx and .pdf) and speaker scripts
midterm/         midterm-stage code, kept for reference
report/          final report
```

## How to run

On Colab, open the notebook with the badge above and choose **Run all** (about 2.5 hours on a T4,
mostly training). Locally, with a GPU:

```bash
pip install -r requirements.txt
python main.py baseline --n 10000              # baseline accuracy and attacks
python main.py train --method fgsm --epochs 10 # Defense A, fast version
python main.py train --method pgd --epochs 30  # Defense A, PGD version
python main.py compare --n 10000               # every model side by side
python main.py filters --n 2000                # Defense B at different strengths, naive vs BPDA
python benchmark.py --n 10000 --aa-n 1000      # eps sweep, AutoAttack, transfer attack
python main.py demo && python export_demo.py   # demo picture and website
python summarize.py                            # results/SUMMARY.md
```

Trained models are saved to `checkpoints/`, which is not committed because of its size.

## Challenges

- The official CIFAR-10 server downloaded at about 50 kB/s on Colab, so we switched to the Hugging Face mirror.
- Fast FGSM training hit **catastrophic overfitting**: robust accuracy peaked at epoch 1 and then fell to 0%.
  We test robustness after every epoch and keep the best checkpoint.
- The JPEG filter blocks gradients, so a naive attack overstates its strength. We attack every filter
  a second time with BPDA.
- Colab sessions reset, so results are saved after every model.

## Limitations

- Small model (ResNet-20) and small 32 × 32 images on one dataset.
- Only L∞ attacks, mainly at ε = 8/255; no physical-world attacks.
- The robust model gives up 22 points of normal accuracy and takes about 5× longer to train.
- The C&W attack failed with a torchattacks library error on Colab (shown as "error" in the results);
  AutoAttack is used as the strong final check instead.

## Team

| Member | Main technical work |
|---|---|
| Syam Sundar Nallamekala | Evaluation pipeline, results and reporting |
| Uma Maram | Attacks (FGSM, PGD) and Defense A, adversarial training |
| Sushmitha Devi Saripalli | Defense B, input filters and the BPDA attack |
| Hemasri Yarlagadda | Benchmarking: ε sweep, AutoAttack, transfer attack |

## References

- Goodfellow et al., *Explaining and Harnessing Adversarial Examples*, ICLR 2015 (FGSM)
- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018 (PGD, PGD training)
- Wong et al., *Fast is Better than Free: Revisiting Adversarial Training*, ICLR 2020 (fast FGSM training)
- Athalye et al., *Obfuscated Gradients Give a False Sense of Security*, ICML 2018 (BPDA)
- Croce and Hein, *Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks*, ICML 2020 (AutoAttack)
