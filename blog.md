# When does masking help RNA pairing?

The first base of a 120-letter RNA is a U. Its partner is an A at position 119. On the page, the two letters are almost as far apart as they can be. In the annotated structure, they meet at the end of a stem.

A model can find that pair by consulting similar RNAs whose structures we already know. What happens when we take those examples away?

**With one template, RNA-JEPA scored 79.30% exact F1.** That beat the public GB.RNA checkpoint by 3.54 points. To find out how much the masked training task contributed, we trained the same network without it. The gap narrowed to 0.49 points.

## What the model could see

A template is a training RNA aligned to the query. Its known pairs suggest where bases might meet in the new molecule. We excluded identical sequences.

Both models used [GB.RNA](https://huggingface.co/genbio-ai/GB.RNA-1.6B) to represent each base in context. We kept that encoder frozen. A trainable network combined its outputs with the alignment evidence to score possible pairs.

![The clean pass receives template evidence at the pair model. The extra masked pass predicts vectors without templates.](docs/method.png)

RNA-JEPA added a training pass that hid a fifth of the bases before encoding and removed all templates. The network predicted a vector for each hidden base and a second vector describing its likely partner. We built the partner target by averaging clean embeddings, weighting candidates by their pairing scores.

## The tie came first

We scored all 1,305 molecules in [bpRNA-TS0](https://huggingface.co/datasets/genbio-ai/rna-secondary-structure-prediction). Both ends of a pair had to match exactly. Each molecule contributed equally, and we averaged over three matched training seeds.

| Templates at prediction time | Supervised | With JEPA | Gain in points |
|---|---:|---:|---:|
| Up to 12 | 81.03% | 81.05% | +0.02 |
| One | 78.80% | 79.30% | +0.49 |
| None | 60.17% | 63.59% | +3.42 |

The first row was the main test. After seeing the tie, we tried removing every template, then keeping only the best alignment. We reused the same six checkpoints and recalibrated thresholds on validation data. The differences use unrounded scores.

![Paired exact F1 differences and 95% bootstrap intervals for all three template settings.](docs/effect.svg)

With one template, the 95% interval was +0.21 to +0.81 points when we resampled molecules while holding the trained models fixed. Keeping the original thresholds also favored JEPA.

## Could we just copy the closest match?

We took the same single alignment and copied its annotated pairs directly. We also ran the public [GB.RNA checkpoint](https://huggingface.co/genbio-ai/GB.RNA-1.6B-bpRNA_secondary_structure_prediction), which predicts pairs without our template library. All four systems faced the same molecules and scoring rules.

![Exact F1 on TS0 for direct transfer, GB.RNA, supervised training and RNA-JEPA.](docs/baselines.svg)

Copying alone scored 69.57%. GB.RNA reached 75.76%. Our supervised network already reached 78.80%, so most of the advantage over GB.RNA was present before we added masked prediction. RNA-JEPA improved on that supervised baseline in all three runs.

Remember U1 and A119? Both models found that pair in every setting for seed 42. With one template, both recovered all 40 pairs of this RNA, `bpRNA_CRW_15573`, without an extra prediction. An average advantage can disappear on an individual molecule.

## What the gain means

Masked prediction helped most when templates disappeared. Still, ordinary supervision with twelve templates outperformed RNA-JEPA with one.

The two follow-up comparisons were exploratory. We reused the test set, and related RNAs can occur across splits. The extra training also bundled more computation with masking and template removal. A fresh family-separated test with an equal-compute control would help tell us how much credit belongs to the prediction target itself.
