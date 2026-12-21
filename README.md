# RNA-JEPA

Does predicting hidden RNA representations help a model recover base pairs when structural templates are scarce?

**The main comparison was a tie.** With a single template, masked context prediction improved exact F1 by **0.49 percentage points** across three matched seeds. This follow-up used the same test set as the main experiment.

[Read the research blog](blog.md) · [Model and training plan](strong/context/plan.yaml) · [Run records](evidence/selection.json)

![Exact F1 differences for three template settings](docs/effect.svg)

## Results

Mean per-molecule F1 on all 1,305 bpRNA-TS0 records. B uses supervised training. C adds masked context prediction. Both trained with up to 12 templates retrieved exclusively from TR0.

| Templates at inference | Exact B | Exact C | C − B in points, 95% interval | Flexible B | Flexible C |
|---|---:|---:|---:|---:|---:|
| [Up to 12 · primary](evidence/full.json) | 81.03% | 81.05% | +0.02 [−0.14, +0.18] | 84.35% | 84.32% |
| [One · exploratory](evidence/single.json) | 78.80% | 79.30% | +0.49 [+0.21, +0.81] | 82.24% | 82.61% |
| [None · exploratory](evidence/none.json) | 60.17% | 63.59% | +3.42 [+3.03, +3.81] | 65.97% | 68.81% |

We matched initialization, batch order and update count for seeds 17, 42 and 73. Checkpoint selection used exact VL0 F1. The two follow-ups held weights fixed and recalibrated thresholds on VL0. Their JSON files also report the original thresholds under `fixed`. Differences use unrounded values. Intervals resample 1,305 molecule IDs 2,000 times after averaging paired differences over seeds. They exclude variation from training seeds and model selection.

Exact scoring requires both coordinates to match. The flexible evaluator filters for AU, GC and GU pairs and permits a shift of one nucleotide at one endpoint. Our local evaluation of the [structure-tuned GB.RNA checkpoint](https://huggingface.co/genbio-ai/GB.RNA-1.6B-bpRNA_secondary_structure_prediction) gave 75.76% exact and 79.13% flexible. Both experimental arms have access to annotated training structures at inference in the first two rows. This comparison does not establish a new benchmark record.

## Check the reported results

From the repository root, run `./run verify` with Python 3.10 or newer. It checks the aggregate arithmetic, seed differences, figures and tables using the committed summaries. No model downloads or GPU are needed. It cannot recompute the bootstrap intervals without per-molecule predictions.

## Reproduce the experiment

Use a clean Linux checkout with Python 3.10, a CUDA GPU supporting BF16, curl and sha256sum. The measured runs used a shared A100. Allow at least 100 GB for model downloads, features and outputs. Chromium is used for the final offline demo check.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r strong/requirements.txt
python -m playwright install chromium
./run smoke
CUDA_VISIBLE_DEVICES=0 ./run reproduce
```

The launcher prepares the earlier short subset for overlap checks, downloads the pinned GenBio data and models, runs the supervised and attention controls, then trains the masked context branch. It reuses complete runs and resumes training at epoch boundaries. Use one writer per checkout. Use a fresh checkout when changing the protocol.

- `strong/` contains the full benchmark, retrieval, training and evaluation. [Split counts](evidence/splits.json) cover 10,814 training and 1,300 validation molecules in addition to TS0.
- `./strong/run context-audit`, `./strong/run single-audit` and `./strong/run ablation-audit` rescore generated predictions. Open `strong/context/index.html` after reproduction to explore 12 molecules offline.
- `rna_jepa/` contains shared utilities and the earlier RNA-FM study. Use `./run all` then `./run revision` for those experiments. On 1,159 shorter molecules, the [initial result](evidence/rna-fm.json) was −0.73 points and [centering with stem averaging](evidence/centered.json) gave +0.13. The [earlier full-set attention objective](evidence/attention.json) gave −0.22.

The original study advanced candidates after a positive mean validation difference. The reproduction launcher reports both directions even if that check fails. It still locks checkpoints and thresholds before testing. Historical summaries in `evidence/` are separate from new run outputs.

## Data and attribution

The [GenBio splits](https://huggingface.co/datasets/genbio-ai/rna-secondary-structure-prediction), [GB.RNA encoder](https://huggingface.co/genbio-ai/GB.RNA-1.6B) and [ModelGenerator scoring code](https://github.com/genbio-ai/ModelGenerator) are pinned in the download scripts. The earlier experiment uses [RNA-FM](https://github.com/ml4bio/RNA-FM) and [MultiMolecule bpRNA-spot-0](https://huggingface.co/datasets/multimolecule/bprna-spot-0) from Singh et al. (2019) and [Chen and Zhu](https://doi.org/10.5281/zenodo.12638419). The component card identifies AGPL-3.0-or-later. Review upstream terms before sharing derived artifacts, including the locally generated sequence gallery.

This repository excludes raw sequences, per-molecule predictions, model weights and caches. The method illustration was generated with GPT Image. The effect plot is drawn from the measured scores.

### Offline article

Install `markdown-it-py==3.0.0` and run `python docs/article.py` to build a self-contained `article.html`. After reproduction, add `--demo strong/context/index.html` to embed the local interactive gallery. The HTML with embedded sequence data stays outside version control.
