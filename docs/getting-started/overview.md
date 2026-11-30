# How ULIE works, in plain words

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

This page is for anyone who wants to understand what ULIE does without knowing GPU programming.
No maths needed. For the engineering detail, read [design/README.md](../design/README.md).

## 1. What ULIE is

ULIE (Universal LLM Inference Engine) is a program that runs large language models (LLMs) and
answers requests from other programs, the same way the OpenAI API does. You start it once with a
model; then any app that can talk to OpenAI can talk to ULIE instead, by changing one address.

- **One readable C++ engine for LLM serving on NVIDIA, AMD and CPU, with honest numbers.**
- One program file. No Python needed to run it.
- Runs on NVIDIA GPUs, AMD GPUs, or just a normal CPU, on Linux, Windows and macOS.
- Status: being built from 2026-11-30. The first release, v0.1.0, is planned for late December
  2026. Nothing on this page works yet.

## 2. The everyday picture: a restaurant kitchen

Think of ULIE as a busy restaurant.

| Restaurant | ULIE | What it does |
|---|---|---|
| Customers | Apps sending requests | They want answers |
| Order form | The OpenAI-style API | Everyone already knows how to fill it in |
| Front desk | The server | Checks the order, turns it into a kitchen ticket, carries dishes out |
| Kitchen ticket in code | Tokens | The model reads numbers, not letters, so text becomes numbered word pieces |
| Head chef's plan for each round | The scheduler | Decides who gets cooked for this round |
| One round of cooking | A step | The kitchen works on many orders at once, a little each |
| Notebook of what is already prepared | The KV cache | So nothing done before is done again |
| Numbered shelves | Memory blocks (pages) | Space for the notebook, handed out shelf by shelf |
| The recipe | The model | The fixed knowledge, read from files |
| Kitchen equipment | The hardware (GPU or CPU) | Different kitchens have different ovens |
| Waiter serving each bite as it is ready | Streaming | Words appear one by one, not all at the end |

## 3. The layers

ULIE is built in layers. Each layer only talks to the one below it, through a small, fixed door.
That keeps the parts simple and lets one layer change without breaking others.

| Layer | Plain job |
|---|---|
| Server | Talks to the outside world over HTTP; checks requests; turns text into tokens and back |
| Engine | Plans each step, keeps the memory notebook, runs the model, picks each next word |
| Ops registry | For each maths job, chooses who does it on this machine |
| Backends | Speak to the hardware: CPU, NVIDIA (CUDA) or AMD (HIP) |
| Hardware | The actual chips |

Picture: [ULIE architecture v2](../images/ulie-architecture-v2.svg).

## 4. The life of one request

1. An app sends: "Write a haiku about rain", and asks for the answer to stream.
2. The **front desk** (server) checks the key and that the request is sensible. A silly request
   (for example, 10 million words) is politely refused.
3. It fills in the model's **chat template**: the exact layout the model was trained on, such as
   "user: ... assistant: ...".
4. The **tokenizer** turns the text into numbers, about one per word piece.
5. The ticket goes to the engine. If the kitchen is completely full, the app is told "busy, try
   again in a moment" instead of waiting forever.
6. At the next step the **scheduler** gives the request a place. First the model reads the whole
   prompt (this is called **prefill**).
7. Then, step after step, it makes **one new word piece per step** (this is called **decode**).
8. After each step the **sampler** picks the next word piece from the model's scores.
9. The front desk turns the number back into text and sends it at once. The app shows words as
   they arrive.
10. When the model says "done", or the length limit is reached, the front desk sends a short
    summary (how many tokens) and closes the stream.

Picture: [life of a request](../images/ulie-request-flow.svg).

## 5. Many users at once

A GPU is like a huge kitchen: cooking one dish at a time wastes most of it. ULIE cooks for many
people in every round.

- **Continuous batching.** New guests are seated as soon as there is room, at any round. Nobody
  waits for a whole group to finish.
- **Token budget.** Each round can handle only so much work. The scheduler shares it fairly:
  people already eating get their next bite first, then new people start.
- **Chunked prefill.** A guest with a very long order gets it in parts, so others keep getting
  served in between.
- **Preemption.** If the kitchen runs out of shelf space, the newest guest is asked to step out and
  starts again a little later. Their work is redone, but nobody else is stuck.

## 6. Memory pages

While answering, the model keeps notes on everything it has already read (the **KV cache**).
Without these notes it would re-read the whole conversation for every new word.

- The notes are stored in fixed-size **blocks**, like numbered shelves. A long conversation uses
  shelves 7, 21 and 40; they do not need to be next to each other. A small list (the **block
  table**) says which shelves belong to whom.
- No shelf is kept empty "just in case", so far more conversations fit at once.
- **Prefix cache.** If two requests start with the same long instructions (for example the same
  system prompt), they share the shelves for that part. ULIE double-checks the actual words every
  time, so sharing can never mix up two different texts.

## 7. Different hardware

ULIE is meant to be **general**: it should work on whatever machine you have.

- **One source, many kitchens.** The GPU code is written once and built for both NVIDIA and AMD.
  The CPU path works everywhere.
- **Look before cooking.** At start-up ULIE checks the hardware: how much memory, which number
  formats it supports, how wide its vector units are. It never guesses from the product name.
- **Fall back, do not fail.** For every maths job there is a list of workers, fastest first. If
  the fastest cannot work on this machine, the next one does it, and ULIE writes a note in the log.
  The last worker on the list is plain and slow but always works.
- **Check any machine.** `ulie doctor` shows what was found; `ulie selftest` checks the maths;
  `ulie bench` measures speed. They write one results file per machine, which goes into the
  [compatibility matrix](../testing/compatibility-matrix.md).
- **Honest numbers.** Speed is reported as a share of what each machine can do at most (its
  "roofline"), not as one headline number from one GPU.

Picture: [how ULIE stays portable](../images/ulie-portability.svg).

## 8. How we know the answers are right

- The same model run in Hugging Face's reference library is the "answer key" (**golden output**).
- On CPU, ULIE's greedy answers must match it **exactly**, word piece for word piece.
- On GPU, they must match too, except at rare "near-ties" where two choices score almost the same
  and tiny rounding can flip them. Those are recorded, not hidden.
- Every GPU maths job is also checked against a plain CPU version (its **twin**).
- The answer keys are locked. Only Santhosh may change them, so a mistake cannot be "fixed" by
  editing the test.

## 9. What can go wrong, and what ULIE does

| Problem | What ULIE does |
|---|---|
| A broken or badly formed request | Refuses it with a clear error (4xx). Never crashes |
| Too many requests at once | Answers "busy, try again" (503) |
| Not enough memory for the model | Refuses to start and says how much is needed and how much is free |
| A fast part does not support this GPU | Uses the next part on the list and logs it |
| A number format the chip lacks (for example BF16 on an old GPU) | Picks a supported one automatically and logs it; refuses only if you forced the missing one |
| The app disconnects halfway | Stops work for that request and frees its memory |
| The GPU hits a fatal error | Logs it and exits; a service manager (systemd, Docker) restarts it |

## 10. What is not in the first release

Many features come later (v0.2 and on toward v1.0): 4-bit models for very large models on small
cards, the GGUF file format, mixture-of-experts models, several GPUs working on one model, tool
calling and structured output, and Apple, Intel or Vulkan GPUs. See [plan/roadmap.md](../plan/roadmap.md).

## 11. Glossary

| Word | Meaning |
|---|---|
| LLM | Large language model: a program that predicts the next piece of text |
| Inference | Using a trained model to produce answers (not training it) |
| Token | A word piece, stored as a number |
| Tokenizer | Turns text into tokens and back |
| Chat template | The exact text layout a model expects for a conversation |
| Prefill | Reading the whole prompt |
| Decode | Producing new tokens one at a time |
| Step | One round of work for all active requests |
| Scheduler | Decides who gets work in each step |
| KV cache | The model's notes on what it already read |
| Block / page | A fixed-size piece of KV memory |
| Prefix cache | Sharing notes for identical openings |
| Sampler | Picks the next token from the model's scores |
| Greedy | Always pick the top-scoring token |
| Temperature | How adventurous random picks are; 0 means greedy |
| Streaming (SSE) | Sending text in small pieces as it is made |
| GPU | A chip with thousands of small cores, good at the maths LLMs need |
| CUDA / HIP | NVIDIA's / AMD's way of programming their GPUs |
| CPU SIMD (AVX2, AVX-512, NEON) | Instructions that let a CPU do several sums at once |
| Kernel | A small program that does one maths job on the GPU or CPU |
| Fallback | Using the next option when the preferred one does not fit |
| Roofline | The most a machine can do; speed is shown as a share of it |
| Golden test | Comparing ULIE's output with a locked reference answer |
| OpenAI-compatible | Same addresses and message format as OpenAI's API |
