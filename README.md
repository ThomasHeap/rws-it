# Instruction Tuning Framework

RWS-IT (reweighted wake-sleep instruction tuning)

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



Prompts use the policy tokenizer's chat template, or the Alpaca prompt format if it has none, so
Alpaca-style SFT models such as `tlc4418/pythia_1.4b_sft_policy` still work. Reward models with a chat
template score a user/assistant conversation; others (e.g. `OpenAssistant/reward-model-deberta-v3-large-v2`)
score a (prompt, response) text pair.
