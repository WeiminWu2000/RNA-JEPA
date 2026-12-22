# RNA-JEPA

[Can JEPA improve RNA secondary structure prediction?](https://weiminwu2000.github.io/blog/rna-jepa.html?updated=1) · [Run records](evidence/selection.json) · [Reproduction](#reproduction)

Given an RNA sequence, predict which bases pair. **RNA-JEPA helped most when structural templates were scarce.** With one template, it reached **79.30% exact base-pair F1**, a gain of **0.49 percentage points** over matched supervision. With up to 12 templates, the two methods effectively tied.

## Dataset

| [GenBio bpRNA split](https://huggingface.co/datasets/genbio-ai/rna-secondary-structure-prediction) | Molecules | Use |
|---|---:|---|
| TR0 | 10,814 | Train the pair model and build the template library |
| VL0 | 1,300 | Select checkpoints and prediction thresholds |
| TS0 | 1,305 | Measure exact base-pair F1 |

A structural template is a similar RNA whose annotated pairs can be mapped to the query by alignment. We retrieved templates only from TR0 and excluded identical sequences. Related RNAs can still occur across splits. [Split records](evidence/splits.json)

## Three experimental settings

Both models use a frozen [GB.RNA encoder](https://huggingface.co/genbio-ai/GB.RNA-1.6B) and a trainable network that combines sequence representations and template evidence.

- **Supervised baseline** learns from annotated base pairs.
- **RNA-JEPA** adds a training pass with 20% of bases masked and all templates removed. It predicts representations of the hidden bases and their likely partners. Pairing scores weight the clean embeddings used to form partner targets.

![The clean pass receives templates at the pair model. The masked training pass predicts vectors without templates.](docs/method.png)

Both models trained with up to 12 templates. We matched initialization, batch order and update count for seeds 17, 42 and 73. At prediction time, we used up to 12 alignments, kept only the best one, or removed template evidence entirely.

## Model performance

Both endpoints of a predicted pair must match the annotation exactly. We give each test molecule equal weight and average across the three seeds. Differences use unrounded scores.

| Templates at prediction time | Supervised | With JEPA | Gain in points |
|---|---:|---:|---:|
| [Up to 12](evidence/full.json) | 81.03% | 81.05% | +0.02 |
| [One](evidence/single.json) | 78.80% | 79.30% | +0.49 |
| [None](evidence/none.json) | 60.17% | 63.59% | +3.42 |

![Paired exact F1 differences and 95% bootstrap intervals](docs/effect-v2.svg)

With one template, RNA-JEPA improved in all three seeds. The 95% bootstrap interval was **+0.21 to +0.81 points**, resampling test molecules while holding the trained models fixed.

## Compared with baselines

| System | Exact F1 on TS0 |
|---|---:|
| Direct template transfer | 69.57% |
| GB.RNA-1.6B checkpoint | 75.76% |
| Matched supervised model | 78.80% |
| RNA-JEPA (one template) | 79.30% |

![Exact F1 for the three baselines and single-template RNA-JEPA](docs/baselines.svg)

Direct transfer copies the closest template’s annotated pairs. The [public GB.RNA checkpoint](https://huggingface.co/genbio-ai/GB.RNA-1.6B-bpRNA_secondary_structure_prediction) uses no template library. All four systems use the same test molecules and scoring rules. [Baseline scores](evidence/baselines.json)

Single-template RNA-JEPA exceeded GB.RNA by **3.54 points**. The matched supervised model already scored 78.80%. The **0.49-point** difference measures the added training procedure, while the GB.RNA comparison measures the difference between complete systems.

In the 120-base RNA `bpRNA_CRW_15573`, U1 pairs with A119 at the end of a stem. With one template and seed 42, both matched models recovered all 40 annotated pairs without extra predictions.

## Limitations

The gain depends on template availability. Supervised prediction with up to 12 templates still outperformed single-template RNA-JEPA. Access to template evidence also differs between RNA-JEPA and GB.RNA.

## Reproduction

Run `./run verify` with Python 3.10 or newer to check the tables and plots against the saved scores. This requires no downloads or GPU.

For training and evaluation, use a clean Linux checkout with Python 3.10, a CUDA GPU supporting BF16, curl and sha256sum.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run smoke
CUDA_VISIBLE_DEVICES=0 ./run reproduce
```

The launcher runs `download`, `prepare`, `train`, `select` and `test` in order. To run one stage, use its name, for example `./run select`. The [training configuration](plan.yaml) and [implementation](rna_jepa/) reproduce the two training approaches. Generated files go to `runs/`. The reported results stay in [evidence/](evidence/).

The method illustration was generated with GPT Image. The result plots use measured scores.
