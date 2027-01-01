---
layout: note
title: "LLM Inference Metrics: TTFT, Tokens/sec"
date: 2026-12-24
upload_date: "2026-12-23T17:30:06-08:00"
category: inference-engineering
episode: "Ep. 1"
series_label: "Inference Engineering · Ep. 1"
duration: "13:32"
duration_iso: "PT13M32S"
youtube_id: "w2h5vQWBxXU"
repo_url: "https://github.com/SWARITSHUKLA/Inference-engineering"
back_url: "/notes.html#cat-inference"
back_label: "Back to Inference Engineering"
description: "First episode of my Inference Engineering series: runtime vs. infrastructure, TTFT, total & perceived tokens/sec, ITL, latency percentiles (P50–P99), end-to-end latency, live ChatGPT demos, and a local GPT-2 vs. Qwen3-1.7B benchmark on an M4 GPU."
---

This is the first lecture in my **Inference Engineering** series, covering both the software and hardware sides of serving large language models efficiently.

Before jumping into optimizations like batching, quantization, caching, or multi-GPU clusters in future episodes, we need a clear way to *measure* inference performance. Here I break down the core serving metrics—**TTFT**, **total and perceived tokens/sec**, **inter-token latency (ITL)**, **latency percentiles (P50–P99)**, and **end-to-end latency**—with live ChatGPT demos and a real streaming benchmark comparing `gpt2` (124M) and `Qwen/Qwen3-1.7B` (1.7B) on a 10-core Apple M4 GPU.

- Watch the full video above (or on [YouTube](https://www.youtube.com/watch?v=w2h5vQWBxXU)) and click any timestamp below to jump directly to that section.
- Explore the companion code, FastAPI SSE server, and benchmark notebook in the [Inference-engineering GitHub repo](https://github.com/SWARITSHUKLA/Inference-engineering).
- For a deeper dive into why decoding is memory-bandwidth bound, see my earlier post on [Batch Size and LLM Inference Efficiency](https://swaritshukla.me/deep-ai/2026/07/21/Batch-Size-and-LLM-Inference-Efficiency.html).

## Timestamps

<ul class="episode-timestamps">
  <li class="episode-ts-item"><a href="#t-0000" class="episode-ts-link" data-seek="0">(00:00)</a><a href="#t-0000" class="episode-ts-title">Intro — What This Series Covers</a></li>
  <li class="episode-ts-item"><a href="#t-0017" class="episode-ts-link" data-seek="17">(00:17)</a><a href="#t-0017" class="episode-ts-title">What Is Inference?</a></li>
  <li class="episode-ts-item"><a href="#t-0029" class="episode-ts-link" data-seek="29">(00:29)</a><a href="#t-0029" class="episode-ts-title">Why Do We Need Inference Engineering?</a></li>
  <li class="episode-ts-item"><a href="#t-0145" class="episode-ts-link" data-seek="105">(01:45)</a><a href="#t-0145" class="episode-ts-title">Two Parts of Inference: Runtime vs Infrastructure</a></li>
  <li class="episode-ts-item"><a href="#t-0200" class="episode-ts-link" data-seek="120">(02:00)</a><a href="#t-0200" class="episode-ts-title">Runtime Optimization (Single GPU)</a></li>
  <li class="episode-ts-item"><a href="#t-0233" class="episode-ts-link" data-seek="153">(02:33)</a><a href="#t-0233" class="episode-ts-title">Infrastructure &amp; Scaling (Multi-GPU &amp; Multi-Region)</a></li>
  <li class="episode-ts-item"><a href="#t-0254" class="episode-ts-link" data-seek="174">(02:54)</a><a href="#t-0254" class="episode-ts-title">Time to First Token (TTFT)</a></li>
  <li class="episode-ts-item"><a href="#t-0322" class="episode-ts-link" data-seek="202">(03:22)</a><a href="#t-0322" class="episode-ts-title">TTFT Live Demo (ChatGPT)</a></li>
  <li class="episode-ts-item"><a href="#t-0416" class="episode-ts-link" data-seek="256">(04:16)</a><a href="#t-0416" class="episode-ts-title">Tokens Per Second (Total TPS &amp; Perceived TPS)</a></li>
  <li class="episode-ts-item"><a href="#t-0550" class="episode-ts-link" data-seek="350">(05:50)</a><a href="#t-0550" class="episode-ts-title">Inter-Token Latency (ITL)</a></li>
  <li class="episode-ts-item"><a href="#t-0618" class="episode-ts-link" data-seek="378">(06:18)</a><a href="#t-0618" class="episode-ts-title">ITL Live Demo (ChatGPT)</a></li>
  <li class="episode-ts-item"><a href="#t-0646" class="episode-ts-link" data-seek="406">(06:46)</a><a href="#t-0646" class="episode-ts-title">Latency Percentiles (P50, P90, P95, P99)</a></li>
  <li class="episode-ts-item"><a href="#t-0819" class="episode-ts-link" data-seek="499">(08:19)</a><a href="#t-0819" class="episode-ts-title">End-to-End Latency</a></li>
  <li class="episode-ts-item"><a href="#t-0946" class="episode-ts-link" data-seek="586">(09:46)</a><a href="#t-0946" class="episode-ts-title">Local Benchmark: GPT-2 (124M) &amp; Qwen3 (1.7B) on M4 GPU</a></li>
  <li class="episode-ts-item"><a href="#t-1112" class="episode-ts-link" data-seek="672">(11:12)</a><a href="#t-1112" class="episode-ts-title">Why Outliers Happen: Prefill vs Decode</a></li>
  <li class="episode-ts-item"><a href="#t-1222" class="episode-ts-link" data-seek="742">(12:22)</a><a href="#t-1222" class="episode-ts-title">Right-Skewed Distributions (Mean vs Median)</a></li>
  <li class="episode-ts-item"><a href="#t-1309" class="episode-ts-link" data-seek="789">(13:09)</a><a href="#t-1309" class="episode-ts-title">Outro</a></li>
</ul>

## Key Metrics &amp; Formulas

<div class="episode-formula-grid">
  <div class="episode-formula-card">
    <h4>Total Tokens/sec (System Throughput)</h4>
    $$\text{Total TPS} = \frac{n}{t}$$
    <p>Total output tokens $n$ produced across a batch divided by the inference duration $t$.</p>
  </div>
  <div class="episode-formula-card">
    <h4>Perceived Tokens/sec (Per User)</h4>
    $$\text{Perceived TPS} = \frac{1}{\text{avg ITL}}$$
    <p>Effective speed seen by a single user. (The video's $\frac{n}{t \cdot T}$ shortcut only holds if every user generates the exact same token count.)</p>
  </div>
  <div class="episode-formula-card">
    <h4>Inter-Token Latency (ITL)</h4>
    $$\Delta t = t_{n+1} - t_n$$
    <p>Gap between two consecutive streamed tokens. Governs how smooth generation feels.</p>
  </div>
  <div class="episode-formula-card">
    <h4>TTFT, Percentiles &amp; End-to-End</h4>
    <p><strong>TTFT</strong> measures wait until the first token arrives. <strong>P50 / P90 / P95 / P99</strong> capture tail behavior where mean/median hide slow requests. <strong>E2E latency</strong> adds network &amp; queuing delay to compute.</p>
  </div>
</div>

## Local Benchmark Results

Run locally on an **Apple M4 (10-core GPU, `mps`, `torch.float16`)** using a FastAPI + Uvicorn SSE streaming endpoint ([`llm_inference_benchmark.ipynb`](https://github.com/SWARITSHUKLA/Inference-engineering/blob/main/chapter%201/llm_inference_benchmark.ipynb)). Each model processed **24 varied requests** (`max_new_tokens=32`, `concurrency=1`, **768 total output tokens**) after a warmup pass.

<div class="benchmark-summary-grid">
  <div class="benchmark-summary-card">
    <div class="benchmark-summary-title">gpt2 (124.4M)</div>
    <div class="benchmark-summary-stats">2.97 RPS · 94.92 tok/s<br>8.09s wall time</div>
  </div>
  <div class="benchmark-summary-card">
    <div class="benchmark-summary-title">Qwen3-1.7B (1,720.6M)</div>
    <div class="benchmark-summary-stats">0.66 RPS · 21.07 tok/s<br>36.44s wall time</div>
  </div>
</div>

<div class="benchmark-table-wrap">
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Metric</th>
        <th>Mean</th>
        <th>Median</th>
        <th>P50</th>
        <th>P95</th>
        <th>P99</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>gpt2</code></td>
        <td>E2E (ms)</td>
        <td>337.11</td>
        <td>336.68</td>
        <td>336.68</td>
        <td>403.85</td>
        <td>450.83</td>
      </tr>
      <tr>
        <td><code>gpt2</code></td>
        <td>TTFT (ms)</td>
        <td>49.00</td>
        <td>44.38</td>
        <td>44.38</td>
        <td>69.19</td>
        <td>74.63</td>
      </tr>
      <tr>
        <td><code>gpt2</code></td>
        <td>ITL (ms)</td>
        <td>9.29</td>
        <td>8.81</td>
        <td>8.81</td>
        <td>14.53</td>
        <td>17.36</td>
      </tr>
      <tr>
        <td><code>Qwen3-1.7B</code></td>
        <td>E2E (ms)</td>
        <td>1518.46</td>
        <td>1487.71</td>
        <td>1487.71</td>
        <td>1694.22</td>
        <td>1705.81</td>
      </tr>
      <tr>
        <td><code>Qwen3-1.7B</code></td>
        <td>TTFT (ms)</td>
        <td>120.43</td>
        <td>99.73</td>
        <td>99.73</td>
        <td>216.20</td>
        <td>224.10</td>
      </tr>
      <tr>
        <td><code>Qwen3-1.7B</code></td>
        <td>ITL (ms)</td>
        <td>45.09</td>
        <td>44.38</td>
        <td>44.38</td>
        <td>50.90</td>
        <td>59.18</td>
      </tr>
    </tbody>
  </table>
</div>

<figure class="benchmark-figure">
  <img src="{{ '/assets/notes/inference-engineering/ep1-latency-distributions.png' | relative_url }}" alt="Histogram and KDE latency distributions for GPT-2 and Qwen3-1.7B showing right-skewed E2E, TTFT, and ITL distributions with P50, P95, and P99 markers">
  <figcaption>Request count vs. latency (ms) with KDE curves and P50 / P95 / P99 markers across 24 streaming requests per model. Every metric exhibits right skewness (mean &gt; median).</figcaption>
</figure>

<figure class="benchmark-figure">
  <img src="{{ '/assets/notes/inference-engineering/ep1-percentile-comparison.png' | relative_url }}" alt="Grouped bar chart comparing P50, P95, and P99 latency percentiles between GPT-2 and Qwen3-1.7B for E2E latency, TTFT, and ITL">
  <figcaption>P50, P95, and P99 comparison between <code>gpt2</code> (124M) and <code>Qwen3-1.7B</code> on Apple M4 MPS.</figcaption>
</figure>

## Transcript

> Lightly edited from YouTube subtitles for readability—removing filler words and fixing minor auto-caption typos—while keeping the wording and examples faithful to the lecture.

<h3 id="t-0000" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="0">00:00</button><span>Intro — What This Series Covers</span></h3>
<p class="transcript-speaker">Swarit Shukla</p>

Hey people, myself Swarit, and today we'll be getting started with inference engineering.

Now, this will be a series of lectures, and I'll be covering inference—both the software part and the hardware part. So you just have to stick with me and we will go through it, okay?

<h3 id="t-0017" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="17">00:17</button><span>What Is Inference?</span></h3>

Now, what is inference? Inference is the second phase where, after training our model, we infer from it. Basically, we take outputs.

<h3 id="t-0029" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="29">00:29</button><span>Why Do We Need Inference Engineering?</span></h3>

Now, why do we need inference engineering all of a sudden? Because in 2017, after the release of the *Attention Is All You Need* paper—famously known as Vaswani et al.—we discovered something called large language models.

Now the main thing about large language models is: as you grow them, or as you scale them, they somehow get better. You don't need to do anything else—just make them bigger, just increase the number of parameters, and the model will start getting better. Of course, that later continued with Chinchilla scaling, though we won't talk about that here right now.

So in your mind, just imagine: as you scale a large language model, it somehow gets better. Now, when you increase model size to billions—and now we are seeing models in the trillions of parameters—to run them efficiently, you need better infrastructure. You cannot simply run them on CPUs; that's simply not possible. To address this issue, we started doing dedicated study into how to make inference better, which concluded as **inference engineering**, and we'll be studying that.

<h3 id="t-0145" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="105">01:45</button><span>Two Parts of Inference: Runtime vs Infrastructure</span></h3>

In inference engineering, you have to take care of two major parts. First is running a single instance of a model on a single GPU, and the second is infrastructure—mainly scaling that thing. So now let's look into them.

<h3 id="t-0200" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="120">02:00</button><span>Runtime Optimization (Single GPU)</span></h3>

The part where we run a single instance of a model on a single GPU is **runtime**, and scaling is **infrastructure**.

In runtime, we have multiple techniques called **batching**, **quantization**, **caching**, and **disaggregation**. You don't need to know all of them right now—I'll be explaining them in later videos. Just understand that these techniques help you make the output better for a single instance of a model on a single GPU. That's it.

<h3 id="t-0233" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="153">02:33</button><span>Infrastructure &amp; Scaling (Multi-GPU &amp; Multi-Region)</span></h3>

In the infrastructure portion, we'll be discussing **multi-GPU clusters**, **GPU topologies**, how model layers are distributed between GPUs, and **multi-region clusters** as well. Once again, you don't need to know all of them before you start—I'll be explaining them as we go on.

<h3 id="t-0254" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="174">02:54</button><span>Time to First Token (TTFT)</span></h3>

Now imagine you are given a model and you need to optimize it for inference. How are you going to do that?

To optimize it for inference, you will need some evaluation metrics that can tell you how good your model is right now. One of them is **Time to First Token (TTFT)**. As its name suggests, the amount of time you spend waiting for the first token to arrive is Time to First Token.

<h3 id="t-0322" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="202">03:22</button><span>TTFT Live Demo (ChatGPT)</span></h3>

Actually, let me show it to you. Here I have ChatGPT open, and let's just ask: *"Hey, how are you? Can you explain me inference?"*

Okay, I'm about to hit enter, and let's see how much time we wait.

So yeah, I didn't have to wait much longer. It was like **300 to 400 milliseconds**, which is pretty fast if you consider that our request traveled through the internet and the network, went to the data center, the GPUs performed inference, and then it traveled back to us. So yeah, 300 to 400 milliseconds of latency is not bad at all.

<h3 id="t-0416" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="256">04:16</button><span>Tokens Per Second (Total TPS &amp; Perceived TPS)</span></h3>

Okay, now our second metric is **Tokens Per Second**. Tokens per second has three subparts—first is **perceived tokens per second**. Let's put those aside for a second and let me give you one mental model.

We are not just doing a single inference for a single user here. We are batching multiple user requests, sending them through the inference system, and generating tokens for all of those users simultaneously—if that makes sense.

So what are we actually doing here? In a batch we'll have multiple users, we send that batch through a model, and we receive outputs. Say in the outputs we have $n$ tokens, so our total token count is $n$, and say the time it took to finish the inference was $t$. Then our **total tokens per second** is:

$$\text{Total TPS} = \frac{n}{t}$$

Now, how is **perceived tokens per second** different? Perceived tokens per second is for a single user. So our formula for perceived tokens per second becomes:

$$\text{Perceived TPS} = \frac{n}{t \cdot T}$$

where you can think of $T$ as the number of users.

> **Correction (`05:34`):** Defining perceived TPS as $\frac{n}{t \cdot T}$ only holds if every user in the batch generates the exact same number of tokens. In general, the more accurate formula (also shown at the bottom of the slide) is:
>
> $$\text{Perceived TPS} = \frac{1}{\text{avg ITL}}$$

<h3 id="t-0550" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="350">05:50</button><span>Inter-Token Latency (ITL)</span></h3>

Now **Inter-Token Latency (ITL)**. What is inter-token latency? It's the time spent between subsequent tokens. So let's say one token is $t_n$ and the next token is $t_{n+1}$. Then the inter-token latency becomes:

$$\Delta t = t_{n+1} - t_n$$

I hope that makes sense.

<h3 id="t-0618" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="378">06:18</button><span>ITL Live Demo (ChatGPT)</span></h3>

And I would like to actually show you. Here we are back at ChatGPT, and we type: *"define inter token latency."*

Just watch—see how the tokens are coming in a stream? The time it took between two tokens is called the inter-token latency.

<h3 id="t-0646" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="406">06:46</button><span>Latency Percentiles (P50, P90, P95, P99)</span></h3>

Now moving on, we have **latency percentiles**. What are latency percentiles? They give you the relation between latency and the percentage of requests completed.

- **P50** means 50% of our requests happened in less than this amount of time.
- **P90** means 90% of our requests happened in this amount of time.
- **P99** means 99% of our requests happened in this specific amount of time.

So you should be asking the question: *why are we not simply going for the mean or median?*

The problem with the median is that you are optimizing for the average. In this case, you should be optimizing for the worst requests. Why? Because let's say your median is **100 milliseconds**, but your worst is **1 second**—10× slower. You should focus on that tail and optimize it instead of only looking at the median. Even if just five users experience that latency, there's a high chance they won't come back and use your product again. So ideally, you should target **P90, P95, and P99** optimizations instead of blindly targeting the mean. I hope that makes sense.

<h3 id="t-0819" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="499">08:19</button><span>End-to-End Latency</span></h3>

Now the final metric I want to talk about is **end-to-end latency**. Let me give you a situation.

Suppose you pick up your phone, open the ChatGPT app, and type a request. You wait for some time $T$ and get a response back. You do not care how fast inference was on the GPU—you care about the time $T$ you waited. So if your inference is super fast, but your queuing or your network is slow, the end user doesn't care that inference was fast. They will just think they waited a long time. Ideally, you should optimize all of them.

Let me give you a specific scenario. Suppose your user is in India, but your servers are in America. Your user types a request; it travels through the network to America, inference happens there, and the response is sent back to India. The distance between India and America is huge, so the request and response have to travel a long way just to reach the end user. Instead of only focusing on GPU inference, you can set up a few servers in India—that's how you reduce some of that latency.

<h3 id="t-0946" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="586">09:46</button><span>Local Benchmark: GPT-2 (124M) &amp; Qwen3 (1.7B) on M4 GPU</span></h3>

So I actually ran some open-source models on my **M4 10-core GPU** locally, and here are the results.

The models I chose were **GPT-2 (124 million parameters)** and **Qwen3 (1.7 billion parameters)**. Each of them had 24 requests to process, and the output tokens were 768 total. <span class="transcript-note">[Editor's note: in the companion notebook, each request generates up to 32 new tokens—24 requests × 32 tokens = 768 total output tokens per model.]</span>

Here, **wall time** is the total real-world time it took for this evaluation to run. GPT-2 was able to process **2.97 requests per second**, and its output tokens per second was **94.92**—considering we're running it locally, that's pretty fast. For **Qwen3**, it was **21.07 tokens/sec**—still very fast when talking about running a model locally.

Now the end-to-end latencies for GPT-2 were: mean **337 ms**, median **336 ms**, and **P50 336 ms** (which is the same, if you ask me), **P95** was **403 ms**, and **P99** was **450 ms**.

<h3 id="t-1112" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="672">11:12</button><span>Why Outliers Happen: Prefill vs Decode</span></h3>

I think I can explain why P99 was 450 ms while the median and mean were close to 336 ms.

If you scroll above, look at the prompts. Some prompts are very small, and some prompts are huge—really, really big. There are two concepts here: **prefill** and **decode**.

When you give a prompt, the model has to perform attention on that prompt. The time the model spends computing attention over the input prompt is called **prefill**, and then it starts generating the subsequent tokens (**decode**). That's why you see P99 reaching 450 ms: because those prompts were bigger, the model had to do more prefill before starting decode.

No worries if you don't fully understand prefill and decode yet—I'll be explaining them in later videos. This is just the quick intuition for why those outliers show up.

<h3 id="t-1222" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="742">12:22</button><span>Right-Skewed Distributions (Mean vs Median)</span></h3>

Looking at the graph, you can tell there are outliers in our data. One statistics detail I want to highlight is that generally, when your **mean is greater than your median**, you get **right skewness**—meaning the graph has a tail toward the right side.

In our measurements, we can see that the mean is greater than the median across every metric: end-to-end latency, time to first token (for example, 49.00 ms vs. 44.38 ms on GPT-2), and inter-token latency. So yes, we can say that all of our graphs are right-tailed graphs.

<h3 id="t-1309" class="transcript-heading"><button type="button" class="transcript-time-btn" data-seek="789">13:09</button><span>Outro</span></h3>

Okay, that's it for the lecture. If you want to contact me, you can find me on [Twitter / X](https://x.com/t0wardsheaven), and I would really appreciate it if you support me on [Buy Me a Coffee](https://buymeacoffee.com/swaritshukla). Right now I don't have any supporters, so I'd really appreciate it if you were my first.

Thank you for sticking with me and watching the whole lecture. See you, bye!
