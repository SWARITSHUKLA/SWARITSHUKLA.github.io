---
layout: note
title: "LLM Fine-tuning"
date: 2026-12-16
category: gen-ai
pdf: "/assets/notes/LLM fine tuning.pdf"
pages: 6
description: "Notes on LLM fine-tuning: instruction fine-tuning, catastrophic forgetting, multi-task fine-tuning, ROUGE evaluation metrics, PEFT, LoRA, and soft prompting."
---

> **Disclaimer**: These notes are intended solely for personal study and reference; they are not detailed or exhaustive, and are not for any monetary or commercial use. Any images or conceptual diagrams referenced belong to DeepLearning.AI.

These notes cover core concepts in fine-tuning large language models:

- **Instruction Fine-tuning**: Full-parameter supervised fine-tuning using prompt-completion pairs, cross-entropy loss, and backpropagation.
- **Catastrophic Forgetting & Multi-task Fine-tuning**: Why single-task fine-tuning can degrade prior capabilities, and mitigating it with multi-task instruction datasets or PEFT.
- **LLM Evaluation & Benchmarks**: Precision, recall, and F1 computation for ROUGE-1, ROUGE-2, and ROUGE-L, along with capability benchmarks such as SWE-Bench.
- **Parameter-Efficient Fine-Tuning (PEFT)**: Training a small subset of parameters or lightweight new modules while keeping base model weights frozen to reduce memory and compute overhead.
- **LoRA (Low-Rank Adaptation)**: Decomposing weight updates into low-rank trainable matrices $A$ and $B$ ($y = Wx + \frac{\alpha}{r}BAx$) while keeping the original weight matrix $W$ frozen.
- **Soft Prompting**: Prepending learnable virtual tokens to input prompts—freezing all base model weights and updating only the new token embeddings—so attention mechanisms steer model outputs.
