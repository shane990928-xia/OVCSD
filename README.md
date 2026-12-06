<div align="center">

# From Scoring to Acting: Outcome-Verified Comparative Self-Distillation for LLM Agents

[![Conference](https://img.shields.io/badge/AAAI-2027-blue.svg)](https://aaai.org/)
[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2607.27937)
[![Code](https://img.shields.io/badge/GitHub-OVCSD-181717.svg?logo=github)](https://github.com/shane990928-xia/OVCSD)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**Xu Xia**<sup>1,2</sup>, **Jinghua Piao**<sup>2,3*</sup>, **Min Yang**<sup>2,4</sup>, **Jiaju Chen**<sup>2,5</sup>, **Xiaochong Lan**<sup>3</sup>, **Yong Li**<sup>2,3*</sup>

<sup>1</sup>Southeast University &nbsp; <sup>2</sup>Zhongguancun Academy &nbsp; <sup>3</sup>Tsinghua University  
<sup>4</sup>Shandong University &nbsp; <sup>5</sup>University of Science and Technology of China  
<sup>*</sup>Co-corresponding authors

</div>

---

## 🔥 News
- **[2026.12]** 🎉 **OVCSD** has been accepted to **AAAI 2027**! Camera-ready paper and training/evaluation code are available in this repository.

---

## 💡 Overview

External procedural knowledge—such as skills, memories, and demonstrations—can elicit strong multi-turn agent behaviors at test time, yet performance drops sharply once external retrieval is removed. Prevailing on-policy self-distillation methods attempt to **internalize** privileged skills by asking a teacher view of the model to *score* student-sampled actions, leaving local preferences unvalidated by environment outcomes and wasting intermediate progress in all-failure rollout groups.

We introduce **Outcome-Verified Comparative Self-Distillation (OVCSD)**, an on-policy framework that shifts privileged supervision from *unverified local scoring* to **outcome-verified acting and state-aligned comparison** for strictly **skill-free deployment**:

<p align="center">
  <img src="assets/overview.png" width="96%" alt="OVCSD Framework Overview"/>
</p>

1. **Prefix-Tree Recovery & Adaptive Backtracking**: Triggered exclusively on zero-signal all-failure student rollout groups ($`\widehat{A}_i = 0`$) , OVCSD aggregates canonicalized failed trajectories into a prefix tree, restores deep shared student states to preserve valid progress, invokes a skill-conditioned view $`\pi_{\bar\theta}^T`$ of the same frozen snapshot, backtracks to shallower ancestors when deep recovery fails, and retains **only continuations verified by terminal task success**.
2. **Bounded Local Contrast at the First Aligned Divergence**: Rather than imitating verified trajectories uniformly, OVCSD locates each verified branch's first state-aligned divergence $(v, d)$ against failed student branches and applies clip-bounded, zero-mean, unit-variance comparative updates ($A_{v,d}^T = c_A\sqrt{m_{v,d}}$, $A_{v,d,i}^S = -c_A/\sqrt{m_{v,d}}$) under the skill-free policy $\pi_\theta^S$.
3. **Conditional Top-$`k`$ Suffix Distillation**: Strictly after the divergence step, OVCSD distills downstream completion behavior via exact forward KL over the teacher's top-$`k`$ tokens plus a residual-probability bucket. At inference time, $\pi_\theta^S$ operates **standalone with zero skill retrieval**.

---

## 📊 Key Results

### 1. Main Benchmark Performance (Strictly Skill-Free Deployment)

Across **ALFWorld** and **WebShop** and three backbone scales—reasoning-enabled **Qwen3-1.7B** (native thinking mode) and direct-action **Qwen2.5-3B / 7B**—OVCSD achieves the highest overall success rate on every benchmark and model scale (`*` denotes test-time skill retrieval; all other rows deploy strictly without skills):

| Model Scale | Method | ALFWorld Pick | Look | Clean | Heat | Cool | Pick2 | **ALFWorld Avg** | WebShop Score | **WebShop Acc** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-1.7B** | Vanilla | 25.0 | 22.2 | 3.1 | 0.0 | 21.4 | 4.2 | 12.5 | 46.5 | 4.7 |
| | SkillCOT\* | 10.5 | 50.0 | 16.1 | 0.0 | 0.0 | 5.0 | 9.4 | 23.0 | 2.3 |
| | GRPO | 71.1 | 41.7 | 36.4 | 40.0 | 31.8 | 31.6 | 46.1 | 67.3 | 38.3 |
| | OPSD | 26.3 | 33.3 | 9.1 | 0.0 | 4.5 | 5.3 | 14.1 | 47.4 | 9.3 |
| | Skill-SD | 52.9 | 37.5 | 69.2 | 42.9 | 60.0 | 36.8 | 52.3 | **81.8** | 53.9 |
| | SDAR | 73.5 | 25.0 | 76.9 | 33.3 | 40.0 | 36.8 | 53.9 | 76.8 | 58.6 |
| | **OVCSD (Ours)** | **96.9** | **83.3** | **91.7** | **75.0** | **71.4** | **74.8** | **83.6** | 77.9 | **62.5** |
| **Qwen2.5-3B** | Vanilla | 44.4 | 11.1 | 6.2 | 15.4 | 28.6 | 12.5 | 21.9 | 6.7 | 0.8 |
| | SkillCOT\* | 51.7 | 66.7 | 48.4 | 0.0 | 4.3 | 10.0 | 28.9 | 0.2 | 0.8 |
| | GRPO | 91.2 | 62.5 | 96.2 | 61.9 | 65.0 | 47.4 | 75.0 | 79.8 | 63.3 |
| | OPSD | 48.8 | 41.7 | 16.7 | 0.0 | 15.8 | 16.7 | 28.1 | 11.3 | 3.1 |
| | Skill-SD | 88.2 | 50.0 | 96.2 | 52.4 | 65.0 | 57.9 | 73.4 | 75.9 | 64.0 |
| | SDAR | **97.1** | 62.5 | **100.0** | 61.9 | 75.0 | 84.2 | 84.4 | 85.0 | 68.0 |
| | **OVCSD (Ours)** | 89.6 | **75.0** | 89.6 | **95.2** | **83.9** | **88.8** | **89.1** | **85.3** | **73.4** |
| **Qwen2.5-7B** | Vanilla | 36.1 | 22.2 | 3.1 | 0.0 | 0.0 | 0.0 | 12.5 | 5.9 | 1.6 |
| | SkillCOT\* | 51.7 | 50.0 | 32.3 | 5.3 | 4.3 | 0.0 | 23.4 | 1.7 | 0.8 |
| | GRPO | 91.2 | 87.5 | 96.2 | 81.0 | 65.0 | 57.9 | 81.2 | 80.9 | 72.6 |
| | OPSD | 50.0 | 60.0 | 22.7 | 21.4 | 17.6 | 9.5 | 32.8 | 4.5 | 2.3 |
| | Skill-SD | 93.9 | **93.8** | 90.9 | **100.0** | 69.2 | 68.4 | 85.1 | 86.1 | 76.5 |
| | SDAR | 94.7 | 75.0 | **100.0** | 86.7 | 68.2 | 78.9 | 85.9 | 89.4 | 82.8 |
| | **OVCSD (Ours)** | **98.2** | 83.3 | 97.9 | **100.0** | **82.1** | **94.4** | **92.2** | **91.2** | **84.4** |

### 2. Efficiency & General Capability Highlights

- **Minimal Privileged Environment Overhead (`<3%`)**: Across 100 updates on ALFWorld (1.7B), prefix replay plus teacher continuations account for only **2.11%** of total environment interactions ($K_{\mathrm{eff}} = 8.17$ vs. nominal $K = 8$), while terminal verification filters out **43.5%** of failed teacher attempts and rescues **74.3%** of intercepted all-failure groups.
- **`2.1×` Sample Efficiency & Low Compute Cost**: Matches GRPO's final 174.3k-action validation success in just **81.4k** total actions (+23.5 points ahead at a matched 123k-action budget), while adding only **18.0%** in end-to-end A100 GPU-hours (4.96 vs. 4.21 GPU-h).
- **Zero General-Capability Degradation**: Full retention of general reasoning and world knowledge on **GSM8K** (`66.1%` vs. `65.0%`), **MMLU** (`60.1%` vs. `60.1%`), and **ARC-Challenge** (`75.3%` vs. `74.9%`).

---

## 🛠️ Getting Started

> **Note**: Update the script paths below if your local directory layout differs.

### 1. Environment Installation

Our training pipeline builds upon **FSDP**, **vLLM** (rollout & teacher continuation), and **Ray** (parallel environment orchestration and prefix replay) on 8× NVIDIA A100-80GB GPUs.

```bash
git clone https://github.com/shane990928-xia/OVCSD.git
cd OVCSD

conda create -n ovcsd python=3.10 -y
conda activate ovcsd
pip install -r requirements.txt
```

Set up the **ALFWorld** (`valid_seen` & training environments) and **WebShop** interactive environments following their official data preparation instructions, and ensure the fixed SkillRL skill bank is placed under `data/skills/` (used solely during training-time teacher recovery).

### 2. Training OVCSD

Key OVCSD hyperparameters (shared across Qwen3-1.7B, Qwen2.5-3B, and Qwen2.5-7B):
- Group size $K = 8$, minimum shared-prefix support $m_{\min} = 2$
- Non-root teacher budget $N_T(v) = 4$, root fallback budget $N_T(v_{\mathrm{root}}) = 1$
- Loss weights $\alpha_{\mathrm{div}} = 1.0$, $\lambda_{\mathrm{suf}} = 0.05$, local advantage scale $c_A = 1.0$, suffix top-$`k = 64`$, reference KL $\beta = 0.01$

```bash
# Train OVCSD on ALFWorld (e.g., Qwen3-1.7B)
bash scripts/train_ovcsd_alfworld.sh

# Train OVCSD on WebShop (e.g., Qwen2.5-7B)
bash scripts/train_ovcsd_webshop.sh
```

### 3. Standalone Skill-Free Evaluation

All OVCSD checkpoints are evaluated strictly under the **skill-free** prompt (`c_∅`, no skill bank queried at test time):

```bash
# Evaluate held-out ALFWorld / WebShop performance
bash scripts/eval_skillfree.sh --checkpoint <path_to_checkpoint> --benchmark alfworld
bash scripts/eval_skillfree.sh --checkpoint <path_to_checkpoint> --benchmark webshop
```

---

## 📝 Citation

If you find OVCSD useful in your research, please consider citing our paper:

```bibtex
@misc{xia2026scoringactingoutcomeverifiedcomparative,
      title={From Scoring to Acting: Outcome-Verified Comparative Self-Distillation for LLM Agents}, 
      author={Xu Xia and Jinghua Piao and Min Yang and Xiaochong Lan and Jiaju Chen and Yong Li},
      year={2026},
      eprint={2607.27937},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2607.27937}, 
}
```

---

## 🙏 Acknowledgments

Our implementation builds upon open-source [verl-agent](https://github.com/langfengQ/verl-agent), [Qwen](https://github.com/QwenLM/Qwen),[ALFWorld](https://github.com/alfworld/alfworld), [WebShop](https://github.com/princeton-nlp/WebShop), and the fixed skill bank released by [SkillRL](https://arxiv.org/abs/2602.08234). We thank the authors for making their environments and resources publicly available.
