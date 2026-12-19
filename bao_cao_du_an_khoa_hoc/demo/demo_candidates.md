# Candidate samples for the demo video

Selected from the saved predictions (seed ensembles). Class order: angry, disgust, fear, happy, neutral, sad, surprise.
Probabilities are those of the seed ensemble; "seeds" counts how many seeds predict the true class.

## Scene 1–2: PartiSet right, ViT Baseline wrong (Hi-EF test set, final model, 5 seeds)

| Sample | Episode | True | PartiSet (p) | ViT Baseline (p of its class / p of true) | Strongest ViT (Trans/Avg) | PartiSet seeds | Baseline seeds |
|---|---|---|---|---|---|---|---|
| **sample01332** | 21 | happy | happy (0.87) | neutral (0.33 / 0.29) | neutral | 5/5 | 1/5 |
| sample01305 | 21 | happy | happy (0.59) | neutral (0.62 / 0.05) | neutral | 5/5 | 0/5 |
| sample01312 | 21 | sad | sad (0.49) | angry (0.35 / 0.24) | sad | 5/5 | 1/5 |
| sample01081 | 16 | happy | happy (0.55) | angry (0.27 / 0.12) | angry | 5/5 | 0/5 |
| sample00225 | 02 | neutral | neutral (0.53) | sad (0.32 / 0.06) | angry | 5/5 | 0/5 |

Recommended: **sample01332** (Baseline and the strongest ViT both answer neutral, PartiSet answers happy with p = 0.87, all seeds agree), the same story as Figure 1.1 of the report.

## Scene 3: listener what-if (development CV, out-of-fold, 10 seeds)

The full model is right; the three retrained listener controls are wrong. These are development samples, so the demo must use the
checkpoint of the fold that held the sample out (fold index 0–4 below), not the final test model, which was trained on them.
The values come from models *retrained* with each control; masking the listener of the full model at inference is a different
operation, so check the live result before recording.

| Sample | Episode | Fold | True | Full (p true) | Listener emptied | Listener ← slot O | Listener from another sample | Seeds | Responder group | Identities in clip III |
|---|---|---|---|---|---|---|---|---|---|---|
| **sample02135** | 39 | 0 | happy | 0.76 | sad (0.20) | sad (0.14) | sad (0.07) | 10/10 | B is the listener proxy | 2 |
| **sample00824** | 12 | 4 | happy | 0.68 | neutral (0.20) | neutral (0.17) | neutral (0.15) | 10/10 | B is the listener proxy | 2 |
| sample01818 | 33 | 4 | angry | 0.63 | happy (0.27) | happy (0.20) | happy (0.19) | 10/10 | B is the listener proxy | 2 |
| sample02660 | 52 | 3 | happy | 0.63 | angry (0.21) | angry (0.29) | angry (0.23) | 10/10 | B is the listener proxy | 2 |

(The value in parentheses is the probability the control gives to the true class.)

## Scene 4: an honest failure (Hi-EF test set)

| Sample | Episode | True | PartiSet (p) | ViT Baseline | Note |
|---|---|---|---|---|---|
| **sample01308** | 21 | sad | happy (0.86) | happy | both models carry a happy context forward; the responder turns sad |
| sample02815 | 53 | angry | happy (0.83) | happy (0.71) | same pattern |

Recommended: **sample01308**, from the same episode as sample01332, which illustrates the "emotion change" limitation discussed in Chapter 6.
