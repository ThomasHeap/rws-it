# Instruction Tuning Framework

RWS-IT (reweighted wake-sleep instruction tuning), with REBEL and DPO baselines, on AlpacaFarm.

## Installation

Requires [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/ThomasHeap/rws-it.git
cd rws-it
uv sync
```

Optional, for faster attention (then set `attn_implementation: "flash_attention_2"`):

```
uv pip install flash-attn --no-build-isolation
```

## Usage

1. Pick a config: `configs/rws_it.yaml`, `configs/dpo.yaml` or `configs/rebel.yaml`. Each extends `configs/base_config.yaml`.

2. Train:
   ```
   uv run python train.py configs/rws_it.yaml
   ```
   Override any setting from the command line:
   ```
   uv run python train.py configs/rws_it.yaml -o learning_rate=1e-6 rws_it.num_samples=4
   ```
   Multi-GPU (data parallel):
   ```
   uv run accelerate launch --num_processes 2 train.py configs/rws_it.yaml
   ```

3. Outputs go to `outputs/<method>/run_<timestamp>/`:
   - `config.json`: the resolved config
   - `logs/metrics.json`, `logs/metrics_plot.png`, `logs/reward_vs_kl.png`: training and periodic-eval metrics
   - `final_metrics.json`: the final evaluation on the full eval set
   - `eval/`: generations from every evaluation, plus AlpacaEval-format files from the final one
   - `checkpoint_epoch_<n>/` and `final_model/`: LoRA adapters (load with `peft.PeftModel.from_pretrained`)

## Evaluation

Every method is evaluated the same way, on AlpacaFarm's 805-prompt evaluation set
(`alpaca_farm_evaluation`). Periodic evaluations use a fixed 200-prompt subset; the final evaluation uses all 805.
For each prompt the policy draws `eval_num_samples` responses by pure sampling at the training temperature
(no top-k, top-p or repetition penalty, so the KL estimate is exact). Metrics, averaged over prompts:

| Metric | Meaning |
| --- | --- |
| `eval_gold_reward` | Gold reward model score of a policy sample. **Primary metric.** |
| `eval_proxy_reward` | Proxy reward model score. Proxy rising while gold falls = over-optimisation. |
| `eval_kl` | Sequence-level KL(policy ‖ reference), estimated from the samples. |
| `eval_win_rate` | Share of prompts where the policy beats the initial policy under the gold reward model (ties count ½). |
| `eval_lc_win_rate` | The same, controlled for response length (AlpacaEval-2-style regression on length difference). |
| `eval_gold_reward_bon` | Gold score of the best of n samples picked by the proxy: inference-time selection, reported separately. |
| `eval_response_length`, `eval_eos_fraction` | Mean response tokens; share of samples that finish with EOS. |
| `eval_distinct_2` | Distinct bigrams across a prompt's samples: diversity. |

Compare methods by **gold reward against KL** (`logs/reward_vs_kl.png`), not against training steps: the
methods differ mainly in how they trade reward for drift from the reference.

### Multiple seeds

```
scripts/run_seeds.sh                    # rws_it, rebel, dpo x seeds 0 1 2
SEEDS="0 1 2 3 4" scripts/run_seeds.sh rws_it rebel
uv run python scripts/aggregate.py outputs
```

`aggregate.py` writes `outputs/summary/summary.md` (mean ± 95% CI over seeds for each final metric),
`summary.csv`, and `reward_vs_kl.png` with every method and seed.

### LLM-judge check

The gold reward model is still a reward model. For an independent check, the final evaluation writes
`eval/alpaca_eval_model_outputs.json` and `eval/alpaca_eval_reference_outputs.json` (the initial policy),
ready for [AlpacaEval](https://github.com/tatsu-lab/alpaca_eval). This calls a paid LLM API:

```
uvx alpaca_eval --model_outputs outputs/rws_it/seed_0/run_*/eval/alpaca_eval_model_outputs.json \
                --reference_outputs outputs/rws_it/seed_0/run_*/eval/alpaca_eval_reference_outputs.json
```

## Models

| Role | Default |
| --- | --- |
| Policy (LoRA, 4-bit base) | `Qwen/Qwen3-1.7B` |
| Proxy reward (RWS-IT / REBEL training) | `Skywork/Skywork-Reward-V2-Qwen3-0.6B` |
| Gold reward (evaluation) | `Skywork/Skywork-Reward-V2-Llama-3.1-8B` |
| Reference | the policy with its LoRA adapter disabled |

Prompts use the policy tokenizer's chat template, or the Alpaca prompt format if it has none, so
Alpaca-style SFT models such as `tlc4418/pythia_1.4b_sft_policy` still work. Reward models with a chat
template score a user/assistant conversation; others (e.g. `OpenAssistant/reward-model-deberta-v3-large-v2`)
score a (prompt, response) text pair.
