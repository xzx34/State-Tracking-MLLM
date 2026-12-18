<h1 align="center">Understanding State Tracking in Multimodal LLMs</h1>
<h3 align="center">A Study of Final-State Sufficiency in Graph Reasoning</h3>

<p align="center">
  Zixiang Xu<sup>1</sup> · Yuyang Peng<sup>2</sup> · Chenxiao Yu<sup>1</sup> · Jiate Li<sup>1</sup> · Yue Zhao<sup>1</sup><br>
  <sup>1</sup>University of Southern California, <sup>2</sup>University of California, Los Angeles
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=Dz5eZ0Kjjg"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-16A34A?style=flat-square&amp;labelColor=1E293B" alt="ICLR 2027 Accepted" height="24"></a>
  &nbsp;
  <a href="https://openreview.net/forum?id=Dz5eZ0Kjjg"><img src="https://img.shields.io/badge/Paper-OpenReview-8C1B13?style=flat-square" alt="Paper on OpenReview" height="24"></a>
  &nbsp;
  <a href="https://xzx34.github.io/state-tracking-mllm/"><img src="https://img.shields.io/badge/Project-Page-2563EB?style=flat-square" alt="Project page" height="24"></a>
  &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" height="24"></a>
  &nbsp;
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.10+" height="24">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#run-it-on-a-model">Run on a model</a> ·
  <a href="#more-settings">More settings</a> ·
  <a href="#citation">Citation</a>
</p>

## News

- **[12/17/2026]** 🎉 Our paper has been accepted to **ICLR 2027**!
- **[12/18/2026]** 🚀 Code and [project page](https://xzx34.github.io/state-tracking-mllm/) released.

## Overview

> A model can answer correctly while its support for the answer depends on how the state was reached.

This repository tests **final-state sufficiency**: once a sequence of updates has produced a state, a model's answer distribution should depend on that state alone. Each test item is a pair of histories that add the same two edges to a graph in opposite orders; the final graph, the question, the valid answers and the presentation (text or image) are identical. For each history we score every valid answer and take the **correct-answer margin**, the advantage in log-likelihood of the correct answer over its strongest valid alternative. We then measure how much the margin changes with the update order, after subtracting the same change for a **matched control**, a question about a property that the updates leave unchanged.

|             | Update 1     | Update 2     | Final graph |
|-------------|--------------|--------------|-------------|
| History H₁₂ | add edge D–A | add edge D–M | K₄          |
| History H₂₁ | add edge D–M | add edge D–A | K₄          |

Question: *What is the degree of D?* · valid answers 0, 1, 2, 3 · correct answer 3 · matched control: *What is the degree of C?* (3 under both histories).

In all seven checkpoints we tested, the margin depends on the update order. Across the two core models, accuracy is perfect under both orders in four conditions, and in three of them the support for the correct answer still depends on the order. See the [project page](https://xzx34.github.io/state-tracking-mllm/) for the results.

## What's in the repository

| Command | What it does |
|---------|--------------|
| `gw gen` | Writes matched histories as text and image prompts (`k4`, `topology`, `final-state`). |
| `gw score` | Scores every valid answer with a local open-weight model. |
| `gw analyze` | Computes margins, order effects, intervals and tests. |
| `gw capture`, `gw intervene` | Stores hidden states and replaces them across histories. |

## Install

Use Python 3.10 or later. Install with `pip install -e .` for prompt generation and analysis, or `pip install -e ".[model]"` for scoring and internal-state analyses.

## Quick start

`examples/scores/` holds the scores of Qwen3-VL-8B-Instruct and Gemma 4 12B IT on the 384 test prompts. Analyze one of them without a GPU:

```sh
gw analyze k4 --scores examples/scores/qwen3_vl.jsonl --output outputs/qwen3_vl.json
```

The output has one entry per score file under `scores`:

- `accuracy`: accuracy overall and by condition.
- `answer_changes`: the number of history pairs whose top answer changes with the update order.
- `cells`: the order effect `E` for each question type and presentation, with a 95% bootstrap interval.
- `theta`: the interaction of the order effect with question type and presentation, with its interval and sign-flip p-value.
- `q_e`: a joint test that the order effect is zero in all four cells.

`holm` gives the p-values adjusted across the score files passed in one call.

## Run it on a model

The scorer needs the log-likelihood of every valid answer, so the model must run locally with open weights. The supported model families are `qwen3_vl`, `gemma4` and `qwen3_5`. Pass a local checkpoint directory as `--model-id` and choose the GPU with `CUDA_VISIBLE_DEVICES`.

```sh
gw gen k4 --config configs/commuting_dense_n4_add_add_v1.json --output-dir data/k4-a
CUDA_VISIBLE_DEVICES=0 gw score data/k4-a/manifest.jsonl --model-id models/qwen3_vl --model-family qwen3_vl --output outputs/k4-a.jsonl
gw analyze k4 --scores outputs/k4-a.jsonl --output outputs/k4-a.json
```

The first command writes 768 prompts and their graph images. The analysis uses the 384 test prompts (instances 24 to 47); the other half is for development.

### Adding a model family

Add an `HFModelSpec` to `MODEL_SPECS` in `src/graph_world/models.py` with the chat template options of the model. Register its end-of-turn token in `ASSISTANT_END_OF_TURN` in `src/graph_world/scoring.py`. Then add the family name to the `--model-family` choices in `src/graph_world/cli.py`.

## More settings

<details>
<summary>Second wording, larger graphs and final-state descriptions</summary>

Each `gw gen` command writes a `manifest.jsonl`. Score it with `gw score` as above, then analyze.

**Second wording.** The same updates with the two node names of each update sentence in reverse order. The analysis compares the order effect of one model under both wordings.

```sh
gw gen k4 --config configs/commuting_dense_n4_add_add_v1.json --output-dir data/k4-b --wording b
gw analyze k4-wording --scores-a outputs/k4-a.jsonl --scores-b outputs/k4-b.jsonl --output outputs/wording.json
```

**Larger graphs.** Five graph families with six and eight nodes. The analysis takes three score files, one per model family, and runs in two steps: the calibration split decides which conditions are eligible, the held-out split gives the results.

```sh
gw gen topology --config configs/commuting_topology_transfer_v1.json --output-dir data/large
gw analyze topology --split calibration --scores outputs/large-qwen3_vl.jsonl outputs/large-gemma4.jsonl outputs/large-qwen3_5.jsonl --output outputs/gates.json
gw analyze topology --split heldout --scores outputs/large-qwen3_vl.jsonl outputs/large-gemma4.jsonl outputs/large-qwen3_5.jsonl --calibration-gates outputs/gates.json --output outputs/large.json
```

**Final-state descriptions.** The prompt also states the final graph, as text or as an image, to see whether this reduces the order effect. The analysis takes the score files of a Qwen3-VL and a Gemma checkpoint and tells them apart by the checkpoint path, so the Gemma path must contain `gemma`.

```sh
gw gen final-state --config configs/final_state_v1.json --output-dir data/final
gw analyze final-state --scores outputs/final-qwen3_vl.jsonl outputs/final-gemma4.jsonl --output outputs/final.json
```

</details>

## Internal states

<details>
<summary>Capture and replace activations and compare models</summary>

`gw capture` stores activations at two positions of the prompt, `gw intervene` replaces the activations of one history with those of the other, and `gw analyze agreement` compares how two models represent the histories.

```sh
CUDA_VISIBLE_DEVICES=0 gw capture data/k4-a/manifest.jsonl --model-id models/qwen3_vl --model-family qwen3_vl --output-dir outputs/qwen
CUDA_VISIBLE_DEVICES=0 gw capture data/k4-a/manifest.jsonl --model-id models/gemma4 --model-family gemma4 --output-dir outputs/gemma
CUDA_VISIBLE_DEVICES=0 gw intervene outputs/qwen/captures.jsonl --model-id models/qwen3_vl --model-family qwen3_vl --output-dir outputs/interventions
gw analyze agreement --captures outputs/qwen/captures.jsonl outputs/gemma/captures.jsonl --output outputs/agreement.json
```

</details>

## Models

The checkpoints used in the paper and their revisions are listed in [docs/models.md](docs/models.md).

## Citation

```bibtex
@inproceedings{xu2027understanding,
  title     = {Understanding State Tracking in Multimodal {LLMs}: A Study of Final-State Sufficiency in Graph Reasoning},
  author    = {Xu, Zixiang and Peng, Yuyang and Yu, Chenxiao and Li, Jiate and Zhao, Yue},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

MIT
