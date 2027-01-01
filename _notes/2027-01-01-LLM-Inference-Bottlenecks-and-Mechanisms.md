---
layout: note
title: "LLM Inference Bottlenecks & Mechanisms (Prefill and Decode)"
date: 2027-01-01
upload_date: "2027-01-01T14:16:48+00:00"
category: inference-engineering
episode: "Ep. 2"
series_label: "Inference Engineering · Ep. 2"
duration: "21:49"
duration_iso: "PT21M49S"
youtube_id: "M0mGTuamlIA"
back_url: "/notes.html#cat-inference"
back_label: "Back to Inference Engineering"
description: "Second episode of my Inference Engineering series: tokenization, prefill vs. decode, the Transformer stack and Mixture of Experts (MoE), NVIDIA H100 SXM compute and HBM3 bandwidth limits, ops-to-byte ratio, arithmetic intensity, the roofline model, batching, and the KV cache VRAM ceiling."
---

This is the second lecture in my **Inference Engineering** series. In [Episode 1]({{ '/notes/LLM-Inference-Metrics-TTFT-Tokens-sec/' | relative_url }}), we covered how to measure LLM serving performance; here we go one level deeper into **how LLM inference actually works** and **what bottlenecks it on real GPU hardware**.

The first half recaps tokenization (with a quick [Tiktokenizer](https://tiktokenizer.vercel.app/) demo), input / reasoning / output token sequences, prefill vs. decode, the Transformer stack, and sparse Mixture of Experts (MoE). The second half derives the core hardware bottleneck math using an **NVIDIA H100 SXM (80 GB)**: compute vs. memory bandwidth, the **ops-to-byte ratio (ridge point)**, **arithmetic intensity**, the **roofline model**, why batching fixes decode, and why the **KV cache** hits a VRAM ceiling.

- Watch the full lecture above (or on [YouTube](https://www.youtube.com/watch?v=M0mGTuamlIA)) and click any timestamp below to jump directly to that section.
- For related deep dives on the blog, see [The Elegance of MoE](https://swaritshukla.me/deep-ai/2026/04/12/the-elegance-of-moe-how-gemma-4s-26b-model-runs-like-a-4b-model.html) and [Batch Size and LLM Inference Efficiency](https://swaritshukla.me/deep-ai/2026/07/21/Batch-Size-and-LLM-Inference-Efficiency.html).

## Timestamps

<ul class="episode-timestamps">
  <li class="episode-ts-item"><a href="#t-0000" class="episode-ts-link" data-seek="0">(00:00)</a><a href="#t-0000" class="episode-ts-title">Intro</a></li>
  <li class="episode-ts-item"><a href="#t-0022" class="episode-ts-link" data-seek="22">(00:22)</a><a href="#t-0022" class="episode-ts-title">LLM Inference Mechanism (3 Token Sequences)</a></li>
  <li class="episode-ts-item"><a href="#t-0117" class="episode-ts-link" data-seek="77">(01:17)</a><a href="#t-0117" class="episode-ts-title">3 Stages of LLM Inference &amp; Tokenization</a></li>
  <li class="episode-ts-item"><a href="#t-0206" class="episode-ts-link" data-seek="126">(02:06)</a><a href="#t-0206" class="episode-ts-title">Tiktokenizer Demo</a></li>
  <li class="episode-ts-item"><a href="#t-0249" class="episode-ts-link" data-seek="169">(02:49)</a><a href="#t-0249" class="episode-ts-title">Reasoning Token Sequences</a></li>
  <li class="episode-ts-item"><a href="#t-0311" class="episode-ts-link" data-seek="191">(03:11)</a><a href="#t-0311" class="episode-ts-title">Prefill &amp; Decode (Prefill Explained)</a></li>
  <li class="episode-ts-item"><a href="#t-0358" class="episode-ts-link" data-seek="238">(03:58)</a><a href="#t-0358" class="episode-ts-title">Decode Explained</a></li>
  <li class="episode-ts-item"><a href="#t-0441" class="episode-ts-link" data-seek="281">(04:41)</a><a href="#t-0441" class="episode-ts-title">The Transformer Stack</a></li>
  <li class="episode-ts-item"><a href="#t-0612" class="episode-ts-link" data-seek="372">(06:12)</a><a href="#t-0612" class="episode-ts-title">Attention, Then FFN (Inside the Transformer Block)</a></li>
  <li class="episode-ts-item"><a href="#t-0714" class="episode-ts-link" data-seek="434">(07:14)</a><a href="#t-0714" class="episode-ts-title">Feed-Forward Network (FFN / MLP)</a></li>
  <li class="episode-ts-item"><a href="#t-0738" class="episode-ts-link" data-seek="458">(07:38)</a><a href="#t-0738" class="episode-ts-title">Mixture of Experts Overview</a></li>
  <li class="episode-ts-item"><a href="#t-0840" class="episode-ts-link" data-seek="520">(08:40)</a><a href="#t-0840" class="episode-ts-title">Mixture of Experts: Sparse Activation &amp; Batching</a></li>
  <li class="episode-ts-item"><a href="#t-1020" class="episode-ts-link" data-seek="620">(10:20)</a><a href="#t-1020" class="episode-ts-title">Inference Bottlenecks: Two GPU Resources (H100 SXM)</a></li>
  <li class="episode-ts-item"><a href="#t-1100" class="episode-ts-link" data-seek="660">(11:00)</a><a href="#t-1100" class="episode-ts-title">Memory Bandwidth (HBM3 to Tensor Cores)</a></li>
  <li class="episode-ts-item"><a href="#t-1140" class="episode-ts-link" data-seek="700">(11:40)</a><a href="#t-1140" class="episode-ts-title">Compute-Bound vs. Memory-Bound (Prefill)</a></li>
  <li class="episode-ts-item"><a href="#t-1244" class="episode-ts-link" data-seek="764">(12:44)</a><a href="#t-1244" class="episode-ts-title">Why Decode is Memory-Bandwidth-Bound</a></li>
  <li class="episode-ts-item"><a href="#t-1432" class="episode-ts-link" data-seek="872">(14:32)</a><a href="#t-1432" class="episode-ts-title">Ops-to-Byte Ratio vs. Arithmetic Intensity</a></li>
  <li class="episode-ts-item"><a href="#t-1541" class="episode-ts-link" data-seek="941">(15:41)</a><a href="#t-1541" class="episode-ts-title">The Roofline Model</a></li>
  <li class="episode-ts-item"><a href="#t-1606" class="episode-ts-link" data-seek="966">(16:06)</a><a href="#t-1606" class="episode-ts-title">Linear Layer Arithmetic Intensity (Y = X · W)</a></li>
  <li class="episode-ts-item"><a href="#t-1713" class="episode-ts-link" data-seek="1033">(17:13)</a><a href="#t-1713" class="episode-ts-title">Prefill vs. Decode on the Roofline Model</a></li>
  <li class="episode-ts-item"><a href="#t-1816" class="episode-ts-link" data-seek="1096">(18:16)</a><a href="#t-1816" class="episode-ts-title">Fixing Decode with Batching</a></li>
  <li class="episode-ts-item"><a href="#t-1917" class="episode-ts-link" data-seek="1157">(19:17)</a><a href="#t-1917" class="episode-ts-title">The KV Cache &amp; VRAM Ceiling</a></li>
  <li class="episode-ts-item"><a href="#t-2107" class="episode-ts-link" data-seek="1267">(21:07)</a><a href="#t-2107" class="episode-ts-title">Next: Optimizing Attention (GQA, MLA, FlashAttention, PagedAttention)</a></li>
  <li class="episode-ts-item"><a href="#t-2132" class="episode-ts-link" data-seek="1292">(21:32)</a><a href="#t-2132" class="episode-ts-title">Outro</a></li>
</ul>

## Key Formulas &amp; Hardware Reference

<div class="episode-formula-grid">
  <div class="episode-formula-card">
    <h4>Ops-to-Byte Ratio (Hardware Ridge Point)</h4>
    $$\frac{989}{3.35} \approx 295\text{ FLOPs/B}$$
    <p>Peak compute ($\text{TFLOPS}$) ÷ memory bandwidth ($\text{TB/s}$) for the NVIDIA H100 SXM (FP16 dense).</p>
  </div>
  <div class="episode-formula-card">
    <h4>Arithmetic Intensity (Algorithm)</h4>
    $$\text{AI} = \frac{\text{FLOPs Performed}}{\text{Bytes Moved}}$$
    <p>Defined for the <strong>workload</strong>. Above the ridge point → compute-bound; below → memory-bandwidth-bound.</p>
  </div>
  <div class="episode-formula-card">
    <h4>Linear Layer ($Y = X \cdot W$, FP16)</h4>
    $$\text{AI} \approx \frac{2 \cdot B \cdot D^2}{2 \cdot D^2} = B$$
    <p>Weight-dominated approximation (assuming $B \ll D$): $2$ ops per multiply-add and $2$ bytes per FP16 weight cancel out, leaving token count $B$.</p>
  </div>
  <div class="episode-formula-card">
    <h4>Prefill vs. Decode (H100 SXM)</h4>
    <p><strong>Prefill</strong> ($B = 1{,}024 > 295$) is <strong>compute-bound</strong>. Single-user <strong>decode</strong> ($B = 1 < 295$) is <strong>memory-bandwidth-bound</strong>—batching up to $B \approx 295$ concurrent users shifts decode toward the ridge point.</p>
  </div>
</div>

<div class="benchmark-table-wrap ref-table">
  <table>
    <thead>
      <tr>
        <th>Example / Resource</th>
        <th>Specification</th>
        <th>Implication</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>H100 SXM Peak Compute</td>
        <td>989 TFLOPS (FP16)</td>
        <td>Dense Tensor Core ceiling</td>
      </tr>
      <tr>
        <td>H100 SXM Memory Bandwidth</td>
        <td>3.35 TB/s (HBM3)</td>
        <td>Ridge point ≈ 295 FLOPs/byte</td>
      </tr>
      <tr>
        <td>H100 SXM VRAM Capacity</td>
        <td>80 GB</td>
        <td>Shared by weights, KV cache &amp; activations</td>
      </tr>
      <tr>
        <td>Llama 3 8B Weights (FP16)</td>
        <td>~16 GB (2 bytes/param)</td>
        <td>Fixed baseline memory footprint</td>
      </tr>
      <tr>
        <td>Llama 3 8B KV Cache (128K, FP16)</td>
        <td>~16 GB / user</td>
        <td>Grows linearly with sequence length</td>
      </tr>
    </tbody>
  </table>
</div>

## Transcript

> Lightly edited from YouTube subtitles for readability—removing filler words and fixing minor auto-caption typos—while keeping the wording and examples faithful to the lecture.

<h3 id="t-0000" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="0">00:00</button><span>Intro</span></h3>
<p class="transcript-speaker">Swarit Shukla</p>

Hey people, myself Swarit, and welcome to Lecture 2 of Inference Engineering. Today we'll be covering **LLM inference mechanisms** and **inference bottlenecks**.

Before we jump into inference bottlenecks, I'd recommend brushing up on your LLM inference concepts—and if you're already comfortable with them, you can skip straight to the inference bottlenecks section using the timestamps above.

<h3 id="t-0022" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="22">00:22</button><span>LLM Inference Mechanism (3 Token Sequences)</span></h3>

Let's start with the LLM mechanism. An LLM works with three types of token sequences:

1. **Input token sequence:** the tokens that you provide as an input.
2. **Reasoning token sequence:** the tokens that the model uses to think through a problem. As a human analogy, when you're given a question, you don't jump directly to the conclusion—you think through it. Reasoning tokens generated by LLMs are for thinking.
3. **Output token sequence:** the tokens that you actually see as the final answer.

<h3 id="t-0117" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="77">01:17</button><span>3 Stages of LLM Inference &amp; Tokenization</span></h3>

In LLM inference generation, there are three stages:

1. **Tokenization**
2. **Prefill**
3. **Decode**

Let's understand **tokenization** first. Tokenization is the process of dividing a string into tokens. Imagine you're typing a prompt into your LLM: you're giving it a string, and that string does not go directly into the LLM. It gets divided into tokens, each token has a **token ID**, and you pass those token IDs to the LLM. The model then runs compute on them and gives you the next token.

<h3 id="t-0206" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="126">02:06</button><span>Tiktokenizer Demo</span></h3>

Let me actually show it to you. Here is **Tiktokenizer**. I've typed the string *"explain me inference engineering?"* (I don't know why Grammarly says it's wrong—leave it!). The string gets divided into **five tokens**: `explain` has its token ID, ` me` has its token ID, ` inference` has its token ID, ` engineering` has its token ID, and `?` has token ID `30`.

<h3 id="t-0249" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="169">02:49</button><span>Reasoning Token Sequences</span></h3>

Coming back—about those reasoning token sequences: some models don't have them and just have input sequences and output token sequences. Most current models, however, include reasoning sequences.

<h3 id="t-0311" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="191">03:11</button><span>Prefill &amp; Decode (Prefill Explained)</span></h3>

Now that we're done with tokenization, let's move on to **prefill** and **decode**.

In **prefill**, we process all of the prompt's input tokens all at once in parallel. We run a forward pass using all of the input tokens and get our first output token. This is the part that sets **Time to First Token (TTFT)**, as explained in the previous video. It's listed here as *compute-bound*—ignore that for a moment, because I'll explain why shortly. Since it's parallel computation, we throw all input tokens into the model at once, run the forward pass, and produce the first output token.

<h3 id="t-0358" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="238">03:58</button><span>Decode Explained</span></h3>

Now let's go on to **decode**. Decode is the stage where we generate subsequent new output tokens. It's a **sequential** approach.

Say we have output token 1: we feed it back into the model to get output token 2, and we keep doing this until the model emits the **end-of-sequence (EOS)** token—a special token that signals it's done generating—or until it hits the maximum token count.

Both prefill and decode use the same underlying Transformer architecture, so let's look into it.

<h3 id="t-0441" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="281">04:41</button><span>The Transformer Stack</span></h3>

The Transformer stack has three layers:

1. **Input embedding**
2. **Transformer block** (repeated $N$ times)
3. **Output layer**

As we discussed, the tokenizer converts our input sequence into token IDs. Those token IDs pass into the **input embedding layer**, which converts them into vectors that represent the tokens.

Then those vectors pass through the **Transformer block**, where we do two things: **attention**, and then the **feed-forward layer** (also known as an **MLP**, or multi-layer perceptron). We repeat this block $N$ times—one block, then another, then another—where $N$ is a hyperparameter.

Finally, in the **output layer**, we convert the final vectors into **logits** and get our next new token.

<h3 id="t-0612" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="372">06:12</button><span>Attention, Then FFN (Inside the Transformer Block)</span></h3>

Let's look inside the Transformer block. As I said, it performs two major computations: **attention** and then the **feed-forward network**.

Focusing on **attention** for a bit: attention essentially calculates how the current token relates to all of the previous tokens. It **cannot look ahead**—the current token cannot attend to future tokens, because we're using the current token to predict the next token.

In this diagram, take token `T4`: it relates strongly with `T3`, somewhat with `T2`, and somewhat with `T1` as well.

<h3 id="t-0714" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="434">07:14</button><span>Feed-Forward Network (FFN / MLP)</span></h3>

After attention, we pass each token through the **feed-forward network**. Loosely and intuitively speaking, you can think of the feed-forward network as where the model stores factual knowledge and learned patterns.

<h3 id="t-0738" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="458">07:38</button><span>Mixture of Experts Overview</span></h3>

In modern LLMs, we often split the feed-forward network into multiple parts called **experts**. In older architectures, we passed every token straight through a single dense feed-forward layer. Now, suppose we have four experts and a **router**. A token goes to the router, and the router decides which **top-$k$** experts it should go into—for example, sending one token to Expert 1 and Expert 3, and another token to Expert 2 and Expert 4.

*(Pardon me—I got carried away and explained Mixture of Experts on the previous slide, and I have a dedicated slide for it next!)*

<h3 id="t-0840" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="520">08:40</button><span>Mixture of Experts: Sparse Activation &amp; Batching</span></h3>

So why do we call this **sparse activation**? Because we aren't activating the entire neural network for a token—the router activates only specific experts. Imagine your MLP layer has 8 units split across 4 experts (2 each). All 8 aren't activated at once; only 2 are activated for a given token. That's why it's called sparse activation.

Now, here's the key catch when **batching** multiple users: **all experts end up active**. Suppose users `U1`, `U2`, `U3`, and `U4` send their tokens to the router, and `U1` goes to Expert 1, `U2` to Expert 2, `U3` to Expert 3, and `U4` to Expert 4. At that step, every expert in the layer is active simultaneously.

<h3 id="t-1020" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="620">10:20</button><span>Inference Bottlenecks: Two GPU Resources (H100 SXM)</span></h3>

Okay, that wraps up our brief recap of LLM inference mechanisms. Now let's move on to **inference bottlenecks**.

To study bottlenecks, let's look at the two major resources on a GPU during inference: **memory** and **compute**. Here we're using the **NVIDIA H100 SXM** GPU as our example, with FLOPs measured in **FP16** (16-bit floating-point). <span class="transcript-note">[Editor's note: FP16 is a 16-bit floating-point format—2 bytes per value.]</span>

<h3 id="t-1100" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="660">11:00</button><span>Memory Bandwidth (HBM3 to Tensor Cores)</span></h3>

Along with memory capacity and compute, a third term enters the picture during inference: **memory bandwidth**—how fast you can move data from VRAM (**HBM**) to the **Tensor Cores** to perform compute.

So an inference system can be bound by three things:

- **Memory capacity** (how much VRAM we have)
- **Memory bandwidth** (how fast data moves from HBM to Tensor Cores)
- **Compute** (how fast Tensor Cores execute FLOPs)

<h3 id="t-1140" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="700">11:40</button><span>Compute-Bound vs. Memory-Bound (Prefill)</span></h3>

Now let's see why **prefill is compute-bound**. Suppose we pass an input prompt of **1,000 tokens**. The model needs to compute the KV cache by running a forward pass over all 1,000 tokens at once.

We fetch Layer 1's weights from **HBM to SRAM**, run the forward pass across all 1,000 tokens, then fetch Layer 2's weights from HBM to SRAM and run the pass, and so on. Notice that we are batching all 1,000 tokens together on a single weight load—so the GPU spends lots of time executing math on all those tokens. That's why **prefill becomes compute-bound**.

<h3 id="t-1244" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="764">12:44</button><span>Why Decode is Memory-Bandwidth-Bound</span></h3>

Now think with me: why is **decode memory-bandwidth-bound**?

In decode, we produce output tokens **sequentially—one by one**. For the first token, we fetch Layer 1's weights from HBM to SRAM and run the forward pass for just *one* token. That forward pass finishes almost instantly, because unlike prefill (1,000 tokens), we only have 1 token! We write the result back, fetch Layer 2's weights to SRAM, run the pass, and repeat through every layer.

Then we move to the next token—and we have to do that *entire weight fetch again*. Then the next token—again.

Compare the two: in prefill, you fetch Layer 1's weights **once** and process all 1,000 tokens. In decode, you fetch the entire model's weights **once for every single token**. That's what makes decode **memory-bandwidth-bound**.

<h3 id="t-1432" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="872">14:32</button><span>Ops-to-Byte Ratio vs. Arithmetic Intensity</span></h3>

How do you actually check whether your inference system is memory-bound or compute-bound? You compare two ratios:

- **Ops-to-byte ratio** — defined for the **hardware**
- **Arithmetic intensity** — defined for the **algorithm**

The **ops-to-byte ratio** is peak compute divided by memory bandwidth:

$$\text{Ops-to-Byte Ratio} = \frac{\text{Peak Compute}}{\text{Memory Bandwidth}}$$

For the **H100 SXM** in FP16, peak compute is **989 TFLOPS** and HBM3 memory bandwidth is **3.35 TB/s**:

$$\frac{989}{3.35} \approx 295 \text{ FLOPs/byte}$$

That value (**295 FLOPs/byte**) is also called the **ridge point**. Meanwhile, **arithmetic intensity** is simply FLOPs performed divided by bytes moved.

<h3 id="t-1541" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="941">15:41</button><span>The Roofline Model</span></h3>

That brings us to the **roofline model**. For the H100 SXM, our ridge point is **295**:

- If arithmetic intensity is **greater than 295**, the workload is **compute-bound**.
- If arithmetic intensity is **less than 295**, the workload is **memory-bandwidth-bound**.

<h3 id="t-1606" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="966">16:06</button><span>Linear Layer Arithmetic Intensity (Y = X · W)</span></h3>

Let's calculate the arithmetic intensity of a linear layer, $Y = X \cdot W$. Arithmetic intensity is work done (FLOPs) divided by bytes moved:

$$\text{AI} = \frac{2 \cdot B \cdot D^2}{2 \cdot D^2} = B$$

Where do those terms come from?

- In the numerator, **$2$** is for the two operations in matrix multiplication (multiply + add), **$B$** is the number of tokens, and **$D^2$** is the size of the weight matrix.
- In the denominator, **$D^2$** is the weight matrix, and **$2$** is because each FP16 weight takes **2 bytes**.

When you divide, the $2$s cancel out and the $D^2$s cancel out—leaving arithmetic intensity equal to **$B$**, the number of tokens! <span class="transcript-note">[Editor's note: this assumes the weight matrix dominates bytes moved relative to activations, which holds when $B \ll D$.]</span>

<h3 id="t-1713" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="1033">17:13</button><span>Prefill vs. Decode on the Roofline Model</span></h3>

Now let's place prefill and decode onto the roofline model using our result $\text{AI} = B$:

- **Prefill:** earlier we used 1,000 tokens; on this slide it's **1,024 tokens**. So $\text{AI} = 1{,}024$, which is well past **295**—making prefill **compute-bound**.
- **Decode:** we only have **1 token** at a time, so $B = 1 < 295$—making decode **memory-bandwidth-bound**.

<h3 id="t-1816" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="1096">18:16</button><span>Fixing Decode with Batching</span></h3>

We can actually fix decode with **batching**. For a single user, $B = 1$. When we raise the number of concurrent users toward the ridge point—say **295 users**—we shift decode out of the deeply memory-bound regime.

Why am I using *tokens* and *users* interchangeably for $B$ here? Because during decode, **each user contributes 1 token per step**. So a batch of 295 users contains 295 tokens in that forward pass.

<h3 id="t-1917" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="1157">19:17</button><span>The KV Cache &amp; VRAM Ceiling</span></h3>

Now let's understand the **KV cache**. In attention, **K** and **V** stand for **key** and **value** pairs. For the current token to attend to all previous tokens, we need their keys and values—and recomputing them on every decode step would be very expensive. So we simply store them in memory.

That introduces a new problem: the KV cache **grows linearly** with sequence length. As we generate more tokens, we have to store more KV pairs—and eventually we hit a **VRAM ceiling**.

Take an **H100 (80 GB VRAM)** running **Llama 3 8B** in **FP16** (briefly, quantization just changes how many bits each parameter uses—FP16 means 16 bits, or **2 bytes** per weight; I'll cover quantization properly in a later video):

- **Model weights:** ~**16 GB** of VRAM
- **KV cache for 1 user at 128,000 tokens:** ~**16 GB** of VRAM

As you can see, VRAM fills up very quickly once multiple users or long contexts enter the picture.

<h3 id="t-2107" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="1267">21:07</button><span>Next: Optimizing Attention (GQA, MLA, FlashAttention, PagedAttention)</span></h3>

To address that in the next video, we'll cover how to **optimize attention**:

- **Grouped-Query Attention (GQA)** and **Multi-Head Latent Attention (MLA)** to shrink the KV cache size
- **FlashAttention** and **PagedAttention** to cut memory traffic and make inference faster

So tune in for Episode 3!

<h3 id="t-2132" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="1292">21:32</button><span>Outro</span></h3>

If you want to reach me, you can find me on [Twitter / X](https://x.com/t0wardsheaven). And if you want to support my work, you can visit [Buy Me a Coffee](https://buymeacoffee.com/swaritshukla)—I still don't have any supporters, so I'd really appreciate it if you were my first.

Thank you for watching the lecture. See you!
