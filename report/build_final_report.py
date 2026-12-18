"""Assemble the project report from the recorded experiment outputs."""

import html
import json
import re
import textwrap
import unicodedata
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (DecodedStreamObject, DictionaryObject, NameObject,
                           NumberObject)


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "results" / "experiment_summary.json").read_text(encoding="utf-8"))
SUMMARY = DATA["summary"]
ROWS = DATA["rows"]


def pct(value):
    return f"{100 * value:.1f}%"


def mean_sd(metric):
    item = SUMMARY[metric]
    return f"{pct(item['mean'])} ± {100 * item['std']:.1f} pp"


table_rows = "\n".join(
    "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in [
        row["seed"], f"{row['baseline_accuracy']:.3f}", f"{row['ga_accuracy']:.3f}",
        f"{row['baseline_f1']:.3f}", f"{row['ga_f1']:.3f}", row["selected_feature_count"]
    ]) + "</tr>" for row in ROWS)

selected_rows = "\n".join(
    f"<tr><td>{row['seed']}</td><td>{html.escape(', '.join(row['selected_features']))}</td></tr>"
    for row in ROWS)

html_doc = f'''<!doctype html>
<html><head><meta charset="utf-8"><title>Hybrid Soft Computing Project</title>
<style>
@page {{ size: A4; margin: 18mm 17mm 19mm; }}
body {{ font: 10.5pt Arial, sans-serif; color: #202938; line-height: 1.45; }}
h1 {{ color: #173b68; font-size: 25pt; margin: 0 0 5mm; }}
h2 {{ color: #173b68; font-size: 16pt; border-bottom: 1px solid #cad5e2; padding-bottom: 2mm; margin-top: 8mm; }}
h3 {{ color: #315a7d; font-size: 12pt; margin-top: 5mm; }}
p, li {{ text-align: left; }}
.subtitle {{ color: #536579; font-size: 13pt; }}
.callout {{ background: #eef4fa; border-left: 4px solid #386cb0; padding: 3mm 4mm; }}
table {{ width: 100%; border-collapse: collapse; margin: 3mm 0 5mm; font-size: 9.5pt; }}
th {{ background: #173b68; color: white; text-align: left; }}
th, td {{ border: 1px solid #cbd5df; padding: 2.2mm; vertical-align: top; }}
figure {{ margin: 4mm 0 6mm; text-align: center; page-break-inside: avoid; }}
figure img {{ max-width: 100%; max-height: 105mm; }}
figcaption {{ color: #536579; font-size: 9pt; }}
.page {{ page-break-before: always; }}
.small {{ font-size: 9pt; color: #536579; }}
</style></head><body>
<h1>Hybrid Soft Computing System</h1>
<div class="subtitle">Neural Network with Genetic Algorithm Optimization</div>
<p><b>Course project · Fall 2026</b></p>
<h2>Abstract</h2>
<p>This project builds a feed-forward neural network from scratch and connects it to a
Genetic Algorithm (GA). The network learns model weights with backpropagation. The GA
searches discrete architecture and training choices and selects groups of input features.
We evaluate the hybrid against a fixed neural-network baseline on three paired data splits.</p>
<div class="callout"><b>Result:</b> the fixed baseline achieved mean test accuracy of
{mean_sd('baseline_accuracy')}; the GA-tuned model achieved {mean_sd('ga_accuracy')}.
The GA did not improve mean test accuracy across these three runs. It selected between
5 and 8 of the 13 original features, and its scores varied more between splits.</div>

<h2>1. Problem and objective</h2>
<p>Given patient measurements, classify whether the record indicates presence or absence
of heart disease. The technical objective is to compare a plain neural network with a
hybrid in which a GA searches network hyperparameters and input-feature groups. This is
an educational machine-learning experiment and is not a clinical diagnostic tool.</p>
<figure><img src="screenshots/hybrid_architecture.svg"><figcaption>Figure 1. Data, GA search, neural-network scoring, and final held-out evaluation.</figcaption></figure>

<h2>2. Dataset and preprocessing</h2>
<p>We use the Cleveland subset of the UCI Heart Disease dataset: 303 records, 13 input
features, and the <code>num</code> target. The label is converted to binary form: 0 means
absence; values 1 through 4 mean presence. The UCI repository identifies the task as
classification and notes missing values. Source: <a href="https://archive.ics.uci.edu/dataset/45/heart+disease">UCI Machine Learning Repository: Heart Disease</a>.</p>
<p>For each seed, records are stratified into training (212), validation (46), and test
(45) sets. Continuous missing values are replaced by the training median and categorical
missing values by the training mode. Continuous measurements are standardized with
training-only statistics. Categorical inputs are one-hot encoded, producing 28 model
columns. The 28 columns are grouped by their 13 original features so the GA keeps or
removes each original feature as a unit. Validation accuracy drives GA fitness; the test
set is held out from the search.</p>

<h2>3. Neural network</h2>
<p>The network is implemented with NumPy. Each layer computes an affine transform followed
by its activation. Hidden layers use a searched activation (ReLU, sigmoid, or tanh); the
two-class output uses softmax. Training uses mini-batch gradient descent and
backpropagation with cross-entropy. The network supports evaluation, prediction, and JSON
save/load.</p>
<figure><img src="screenshots/nn_training_loss_seed_1.svg"><figcaption>Figure 2. Training and validation loss for the fixed baseline, seed 1.</figcaption></figure>

<h2>4. Genetic Algorithm and integration</h2>
<p>The GA reuses the design of the Assignment 1 C++ toolbox, ported to Python. Its integer
chromosome encodes hidden-layer count, neuron counts, activation, learning rate, batch
size, epoch count, and one binary gene per original input feature. Tournament selection,
two-point crossover, random-reset mutation, generational replacement, and two elites are
used. An all-zero feature mask is repaired. Fitness is validation accuracy minus 0.02
times the fraction of original features selected. The GA selects settings; the neural
network performs the final prediction.</p>

<h2>5. Experimental setup and results</h2>
<p>The baseline is a fixed network with one hidden layer of 16 ReLU units, learning rate
0.01, batch size 16, and 100 epochs. The GA uses a population of 20 and at most 20
generations. Each method uses the same split within each seed. We report accuracy and F1
on the held-out test set; three seeds are shown below.</p>
<table><thead><tr><th>Seed</th><th>Baseline accuracy</th><th>GA accuracy</th><th>Baseline F1</th><th>GA F1</th><th>GA features</th></tr></thead><tbody>{table_rows}</tbody></table>
<table><thead><tr><th>Metric (mean ± standard deviation)</th><th>Fixed NN</th><th>GA-tuned NN</th></tr></thead><tbody>
<tr><td>Test accuracy</td><td>{mean_sd('baseline_accuracy')}</td><td>{mean_sd('ga_accuracy')}</td></tr>
<tr><td>Test precision</td><td>{mean_sd('baseline_precision')}</td><td>{mean_sd('ga_precision')}</td></tr>
<tr><td>Test recall</td><td>{mean_sd('baseline_recall')}</td><td>{mean_sd('ga_recall')}</td></tr>
<tr><td>Test F1</td><td>{mean_sd('baseline_f1')}</td><td>{mean_sd('ga_f1')}</td></tr>
</tbody></table>
<figure><img src="screenshots/test_accuracy_comparison.svg"><figcaption>Figure 3. Paired test accuracy across the three seeded splits.</figcaption></figure>
<figure><img src="screenshots/ga_feature_selection.svg"><figcaption>Figure 4. Number of runs in which the GA selected each original input feature.</figcaption></figure>

<h2>6. Discussion and limitations</h2>
<p>The GA improved test accuracy in one split and scored below the baseline in two. Its
mean accuracy was 1.5 percentage points lower, and its test-accuracy standard deviation
was much higher. The results therefore do not support a claim that this GA setup
consistently improves generalization. The GA did reduce the input set, but the selected
features differed across runs. The validation set is small, so its fitness estimates are
noisy; the search can favor settings that fit one split particularly well. Three splits
of a 303-record dataset are not enough to establish broad performance. More repeated
stratified evaluation or nested cross-validation would be needed for a stronger study.</p>
<p>The reference model is one fixed configuration and was not tuned separately,
while the GA receives an additional search budget. This comparison tests the current
GA workflow against that fixed reference; it is not a claim about every possible
neural-network or GA configuration.</p>

<h2>7. Conclusion</h2>
<p>The team integrated a from-scratch neural network with a GA that tunes hyperparameters
and selects original input features. The implementation demonstrates the hybrid search
workflow and produces reproducible per-seed outputs. In the current three-run comparison,
the fixed neural network performed slightly better on average and more consistently.
The results make the comparison useful even though the GA did not win: they show why
validation design, repeated evaluation, and honest reporting matter.</p>

<h2>Appendix: AI-use disclosure</h2>
<p>AI assistance helped organize the preprocessing and experiment workflow, review the
train/validation/test separation, and draft parts of the Member 4 methodology and report.
The team should review all generated code and text, understand the implementation, and
add each member's actual AI use before final submission.</p>
<p class="small">Reproduction command: <code>python experiments.py --population 20 --generations 20 --seeds 1 2 3</code>.<br>
Detailed per-run metrics: <code>results/experiment_results.csv</code>. Full run records and
models: <code>results/runs/</code>.</p>
</body></html>'''

html_path = HERE / "final_report.html"
html_path.write_text(html_doc, encoding="utf-8")

md_rows = "\n".join(
    f"| {r['seed']} | {r['baseline_accuracy']:.3f} | {r['ga_accuracy']:.3f} | "
    f"{r['baseline_f1']:.3f} | {r['ga_f1']:.3f} | {r['selected_feature_count']}/13 |"
    for r in ROWS)
md = f'''# Hybrid Soft Computing System

Neural Network with Genetic Algorithm Optimization · Course Project · Fall 2026

## Abstract

This project builds a feed-forward neural network from scratch and connects it to a Genetic Algorithm (GA). The network learns model weights with backpropagation. The GA searches discrete architecture and training choices and selects groups of input features. Across three paired splits, the fixed baseline mean test accuracy was {mean_sd('baseline_accuracy')}; the GA-tuned model achieved {mean_sd('ga_accuracy')}. The GA did not improve the mean test accuracy in this experiment.

## Problem and dataset

The task is binary classification on the Cleveland subset of the UCI Heart Disease dataset: 303 records, 13 original inputs, and a target mapped to absence (`num=0`) or presence (`num>0`). UCI identifies it as a classification dataset and notes missing values. Source: [UCI Machine Learning Repository: Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).

Each seed creates stratified training, validation, and test partitions of 212, 46, and 45 records. Continuous missing values use the training median; categorical missing values use the training mode. Continuous measurements use training-only standardization. Categorical inputs are one-hot encoded to 28 model columns, grouped under their 13 original features for GA feature selection. The validation set determines GA fitness. The test set is held out from model search.

## Model and GA

The NumPy neural network uses affine layers, hidden ReLU/sigmoid/tanh activations, softmax output, mini-batch gradient descent, and backpropagation with cross-entropy. It supports evaluation, prediction, and JSON save/load.

The GA reuses the design of the Assignment 1 C++ toolbox, ported to Python. Its integer chromosome encodes architecture, activation, learning rate, batch size, epoch count, and a binary mask over the 13 original features. Operators are tournament selection, two-point crossover, random-reset mutation, generational replacement, and two elites. Fitness is validation accuracy minus 0.02 times the share of original features selected. The neural network performs prediction; GA searches its settings.

## Results

The fixed baseline uses one hidden layer with 16 ReLU units, learning rate 0.01, batch size 16, and 100 epochs. GA settings: population 20, at most 20 generations.

| Seed | Baseline accuracy | GA accuracy | Baseline F1 | GA F1 | GA features |
|---:|---:|---:|---:|---:|---:|
{md_rows}

| Metric | Fixed NN mean ± SD | GA-tuned NN mean ± SD |
|---|---:|---:|
| Test accuracy | {mean_sd('baseline_accuracy')} | {mean_sd('ga_accuracy')} |
| Test precision | {mean_sd('baseline_precision')} | {mean_sd('ga_precision')} |
| Test recall | {mean_sd('baseline_recall')} | {mean_sd('ga_recall')} |
| Test F1 | {mean_sd('baseline_f1')} | {mean_sd('ga_f1')} |

![Test accuracy across splits](screenshots/test_accuracy_comparison.svg)

![GA feature selections](screenshots/ga_feature_selection.svg)

![Hybrid architecture](screenshots/hybrid_architecture.svg)

![Baseline training loss, seed 1](screenshots/nn_training_loss_seed_1.svg)

The GA improved accuracy in one split and scored below the baseline in two. Its mean accuracy was 1.5 percentage points lower, with higher variation. The results do not support a claim of consistent improvement. The dataset and test sets are small, and three runs are limited evidence; stronger evaluation would require more repeated stratified splits or nested cross-validation. The baseline is one fixed configuration rather than a separately tuned model, while the GA receives an additional search budget.

## Conclusion

The project demonstrates an integrated GA and neural-network workflow. In the current comparison, a fixed network performed slightly better on average and more consistently. All per-run outputs are retained in `results/` for review and reproduction.

## Team task split

| Member | Assigned work |
|---|---|
| M1 | Network architecture, configuration, initialization, forward propagation and activations |
| M2 | Backpropagation, losses, training, evaluation, prediction, saving/loading and gradient check |
| M3 | Adapt the Assignment 1 GA toolbox, encode settings/features, define fitness/operators and integrate the hybrid |
| M4 | Select the application/dataset, preprocess and split data, compare plain and GA-tuned NN, prepare screenshots, assemble report/appendix and ZIP |
| All | Understand the complete implementation and provide an AI-use entry |

## AI-use disclosure

### Initial M4 plan before implementation assistance

The team task split assigned M4 to choose and justify the dataset, preprocess it, create training/validation/test splits, compare the plain NN with the GA-tuned NN, capture runs, assemble report sections, collect AI-use entries, and package the submission. The project already contained the Cleveland Heart Disease CSV and a temporary loader, so the implementation plan was to replace that loader and keep the expected data interface.

### M4 AI use and prompts

AI assistance was used incrementally to interpret the assigned M4 tasks, implement the preprocessing and comparison workflow, review data leakage and results, and assemble the report. The English translations of prompts used in this conversation are: “How can we do this work?”; “Please complete these M4 tasks”; “Review the work and verify that everything is correct”; and “Try exporting the PDF again, omit the footer, and follow the project requirements and task split.” The original Arabic wording is in `ai_usage_appendix_m4.md`.

M1, M2 and M3 should each add their own initial design, AI-use description, and actual prompts. Do not submit this appendix as complete until those entries are collected.

Reproduce with: `python experiments.py --population 20 --generations 20 --seeds 1 2 3`.
'''
(HERE / "final_report.md").write_text(md, encoding="utf-8")

def write_pdf(markdown, path):
    """Typeset the report with standard PDF fonts, without a browser dependency."""
    blocks = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line or line.startswith("```") or re.fullmatch(r"[-|: ]+", line):
            if not line:
                blocks.append(("", 0, "F1", 0))
            continue
        level = len(line) - len(line.lstrip("#"))
        if level:
            line = line[level:].strip()
            size, font, gap = (21, "F2", 12) if level == 1 else ((15, "F2", 10) if level == 2 else (12, "F2", 7))
        else:
            size, font, gap = (8.5, "F3", 3) if line.startswith("|") else (10, "F1", 4)
            line = line.replace("**", "").replace("`", "")
            line = re.sub(r"!?\[([^\]]+)\]\([^)]*\)", r"[Figure: \1 - see report/screenshots/]", line)
            line = re.sub(r"^[-*] ", "• ", line)
        line = line.replace("±", "+/-").replace("·", " - ").replace("–", "-").replace("—", "-")
        line = line.replace("“How can we do this work?”", "How can we do this work?")
        line = unicodedata.normalize("NFKD", line).encode("ascii", "ignore").decode("ascii")
        line = line.replace("•", "- ").replace("→", "->")
        width = 92 if size < 10 else (90 if size <= 10 else 72)
        for wrapped in textwrap.wrap(line, width=width, break_long_words=True, break_on_hyphens=False) or [""]:
            blocks.append((wrapped, size, font, gap))

    page_w, page_h = 595.28, 841.89
    left, top, bottom = 52, 790, 52
    pages, current, y = [], [], top
    for item in blocks:
        text, size, font, gap = item
        if not text:
            y -= 5
            continue
        needed = size * 1.45 + gap
        if y - needed < bottom:
            pages.append(current)
            current, y = [], top
        current.append((text, size, font, gap, y))
        y -= needed
    if current or not pages:
        pages.append(current)

    writer = PdfWriter()
    font_specs = {
        "F1": ("/Helvetica", "/Type1"),
        "F2": ("/Helvetica-Bold", "/Type1"),
        "F3": ("/Courier", "/Type1"),
    }
    font_objects = {}
    for key, (base, subtype) in font_specs.items():
        font_objects[key] = writer._add_object(DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject(subtype),
            NameObject("/BaseFont"): NameObject(base),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }))

    for page_number, page_lines in enumerate(pages, start=1):
        page = writer.add_blank_page(width=page_w, height=page_h)
        resources = DictionaryObject({NameObject("/Font"): DictionaryObject({
            NameObject(f"/{key}"): ref for key, ref in font_objects.items()
        })})
        page[NameObject("/Resources")] = resources
        ops = ["0.10 0.23 0.39 rg"]
        for text, size, font, gap, baseline in page_lines:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"BT /{font} {size} Tf 1 0 0 1 {left} {baseline:.2f} Tm ({escaped}) Tj ET")
            if font == "F2" and size >= 15:
                rule_y = baseline - 4
                ops.append(f"0.72 0.79 0.87 RG 0.6 w {left} {rule_y:.2f} m {page_w-left} {rule_y:.2f} l S 0.10 0.23 0.39 rg")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    with Path(path).open("wb") as f:
        writer.write(f)


pdf_path = HERE / "final_report.pdf"
write_pdf(md, pdf_path)
reader = PdfReader(str(pdf_path))
pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
if len(reader.pages) < 2 or "Results" not in pdf_text or "Conclusion" not in pdf_text:
    raise RuntimeError("PDF export verification did not find expected report sections")
print(f"Created and checked {pdf_path} ({len(reader.pages)} pages)")
