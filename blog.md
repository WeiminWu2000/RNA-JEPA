# When does masking help RNA pairing?

The first base of a 120-letter RNA is a U. Its partner is an A at position 119. On the page, the two letters are almost as far apart as they can be. In the annotated structure, they meet at the end of a stem.

A model can find that pair by consulting similar RNAs whose structures we already know. What happens when we take those examples away?

We trained two models to predict which bases pair. One also practiced predicting hidden parts of an RNA from the surrounding sequence. **With up to twelve structural templates, the two models tied. With just one template, the model that practiced on masked RNA gained half an F1 point.**

## What the model could see

A template is a training molecule aligned to the query. If two bases pair in that molecule, the alignment suggests where a pair might sit in the query. We searched the training split alone and skipped identical sequences. Several templates can support the same pair or disagree about it.

Both models used [GB.RNA](https://huggingface.co/genbio-ai/GB.RNA-1.6B) to represent each base in context. We kept that encoder frozen. A trainable network combined its outputs with the alignment evidence to score possible pairs.

![The clean pass receives template evidence at the pair model. The extra masked pass predicts vectors without templates.](docs/method.png)

The second model also made a training pass with roughly one fifth of its bases hidden in short stretches. We masked the letters before encoding and removed every template from this pass. The network tried to predict two things from the remaining evidence. What would the clean encoder have seen at each missing position? And what would a likely partner look like?

For the second target, we averaged the vectors of possible partners, giving more weight to those the clean model scored highly. This is the JEPA idea in this experiment. The prediction targets are vectors that describe each base in context.

## The tie came first

We scored all 1,305 molecules in [bpRNA-TS0](https://huggingface.co/datasets/genbio-ai/rna-secondary-structure-prediction). Both ends of a pair had to match exactly. Each molecule contributed equally, and we averaged over three matched training seeds.

| Templates at prediction time | Supervised | With JEPA | Gain in points |
|---|---:|---:|---:|
| Up to 12 | 81.03% | 81.05% | +0.02 |
| One | 78.80% | 79.30% | +0.49 |
| None | 60.17% | 63.59% | +3.42 |

The first row was the main test. After seeing the tie, we tried removing every template, then keeping only the best alignment. We reused the same six checkpoints and recalibrated thresholds on validation data. The differences use unrounded scores.

![Paired exact F1 differences and 95% bootstrap intervals for all three template settings.](docs/effect.svg)

With one template, all three seeds improved. The 95% interval was +0.21 to +0.81 points when we resampled molecules while holding the trained models fixed. Keeping the original thresholds also favored JEPA.

Remember U1 and A119? Both models found that pair in every setting for seed 42. With one template, both recovered all 40 pairs of this RNA, `bpRNA_CRW_15573`, without an extra prediction. An average advantage can disappear on an individual molecule.

## What the gain means

The larger gain came where both models struggled most. Even the best score without templates fell well below ordinary supervision with templates. The evidence suggests that masked training softened the cost of losing structural information.

The two follow-up comparisons were exploratory. We reused the test set, and related RNAs can occur across splits. The extra training also bundled more computation with masking and template removal. A fresh family-separated test with an equal-compute control would help tell us how much credit belongs to the prediction target itself.
