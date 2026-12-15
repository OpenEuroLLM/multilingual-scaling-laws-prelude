# Multilingual Scaling Laws Prelude: validation loss

Final validation losses of the dense multilingual models (Qwen3 architecture) trained by OpenEuroLLM for the scaling laws prelude study. There are 4 model sizes (N_Porian = 0.21B, 0.39B, 0.71B and 1.26B), token budgets D from 6B to 300B tokens, and a grid of learning rates and global batch sizes at each (N, D).

Every run uses a Warmup-Stable-Decay (WSD) learning-rate schedule: warmup, then a constant ("stable") learning rate, then an anneal to zero over the last 20% of the token budget. Each file records the validation loss at a different point of that schedule:

| File | Checkpoint | Tokens seen | Run name pattern |
|---|---|---|---|
| [`stable.csv`](stable.csv) | The stable phase continued to the full budget D, with no decay | D | `..._end<D>BT`, `..._stable<D>BT` |
| [`predecay.csv`](predecay.csv) | The branch point where the decay would start, still at the constant learning rate | 0.8 D | `..._branch<D>BT` |
| [`decay.csv`](decay.csv) | After the learning rate has been annealed to zero at budget D: the fully trained run | D | `..._decay<D>BT` |

## Columns

| Column | Meaning |
|---|---|
| `run_name` | Training run, `qwen3_dense_<size>_ne_lr<lr>_gbsz<gbsz>_<stage><D>BT` |
| `N_ne` | Non-embedding parameters (transformer blocks only) |
| `N_Porian` | N_ne plus the output embedding ([Porian et al., 2024](https://arxiv.org/abs/2406.19146)). Embeddings are tied, so this equals the total parameter count |
| `lr` | Peak learning rate |
| `gbsz` | Global batch size, in sequences of 4096 tokens |
| `D_budget` | Token budget of the run (the D in the run name) |
| `iteration` | Training step of the checkpoint |
| `tokens_seen` | `iteration × gbsz × 4096` |
| `val_loss` | Validation cross-entropy loss (nats per token) |
| `val_loss_ppl` | Validation perplexity, `exp(val_loss)` |

## Source

The losses are the Megatron-LM `lm loss` evaluated on the held-out validation split of the OpenEuroLLM multilingual training data mix, at each run's final checkpoint for the given stage. Runs were trained on LUMI, Leonardo and MareNostrum 5.

They were exported to `training/results/val_loss/<stage>.csv` and processed with `scaling_laws/preprocess.py` in the project's scaling-laws code repository (not public). That step parses the hyperparameters from the run name and drops two kinds of rows: checkpoints not at the expected step (runs still training or stale), and runs whose 2000-step warmup exceeds 30% of their training steps. No outliers have been removed.
