---
type: lecture
course: "[[_CS6304 ATML|CS6304 ATML]]"
source:
  - "[[Model Compression and Inference Notes.pdf]]"
  - "[[ATML Lec 20.pdf]]"
  - "[[ATML Lec 21.pdf]]"
  - "[[ATML Lec 22 (1).pdf]]"
  - "[[ATML Lec 22 (2).pdf]]"
  - "[[ATML Lec 23 (1).pdf]]"
  - "[[ATML Lec 23 (2).pdf]]"
  - "[[ATML Lec 24.pdf]]"
  - "[[ATML Lec 25.pdf]]"
  - "[[ATML Lec 26.pdf]]"
tags:
  - atml
  - course/cs6304
  - model-compression
  - pruning
  - quantization
  - inference
title: ATML — Lecture 13 — Model Compression
lecture: 13
aliases:
  - Model Compression
  - ATML Lecture 13
---

%% nav:start %%
[[_CS6304 ATML|CS6304 ATML]] · ← [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning]]
%% nav:end %%

# ATML — Lecture 13 — Model Compression

*[[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning|Lecture 12]] spent more compute at inference to get better answers from a fixed model. This lecture goes the other way: it makes the model itself cheaper to store and run, while losing as little accuracy as possible. It starts from why large models are expensive and why a smaller model can still generalize (double descent), frames compression as a trade-off between rate and distortion, and then works through the four families: pruning, quantization, low-rank approximation and knowledge distillation, ending with feature-level and LLM distillation. The last part turns to a trained model's inference cost and the two ways to cut it, a smaller KV cache and speculative decoding.*

The professor's notes for the whole topic, [[Model Compression and Inference Notes.pdf|Model Compression and Inference Notes]] (26 pages), are now the reference: every section has been checked against them, everything they contain is included, and where they settle a point the class notes left unclear the flag below says so. The class-note sources are your class notes [[ATML Lec 20.pdf|ATML Lecture 20]] (pages 3–5, from "Model Compression" on), [[ATML Lec 21.pdf|ATML Lecture 21]] (10 pages), and two sets of [[ATML Lec 22 (1).pdf|Lecture 22]] notes: the paper notebook [[ATML Lec 22 (1).pdf|Lecture 22 (1)]] (4 pages, 12 Nov 2026) and the Notability [[ATML Lec 22 (2).pdf|Lecture 22 (2)]] (11 pages). [[#1. Why Compress a Model|§1]]–[[#2. Compression as Rate–Distortion|§2]] come from [[ATML Lec 20.pdf|Lecture 20]], [[#3. Pruning|§3]] and [[#4.1 Mapping reals to integers|§4.1]]–[[#4.5 What quantization touches, and integer arithmetic|§4.5]] from [[ATML Lec 21.pdf|Lecture 21]], and [[#4.6 Quantize and dequantize along the network|§4.6]]–[[#6. Knowledge Distillation|§6]] from [[ATML Lec 22 (2).pdf|Lecture 22]]. [[#6.9 Gradient conflict between the CE and KD terms|§6.9]]–[[#7. Distillation for LLMs|§7]], plus additions to [[#6.2 Logit matching and the combined loss|§6.2]], [[#6.4 Hard labels vs soft labels|§6.4]] and [[#6.7 The accuracy gap and dark knowledge|§6.7]], come from two sets of [[ATML Lec 23 (1).pdf|Lecture 23]] notes (17 Nov 2026): your friend's paper notebook [[ATML Lec 23 (1).pdf|Lecture 23 (1)]] (4 pages) and your Notability [[ATML Lec 23 (2).pdf|Lecture 23 (2)]] (8 pages). [[#7.1 How LLM distillation differs from classical KD|§7.1]]–[[#7.3 Forward vs reverse KL — where the student puts its mass|§7.3]], [[#7.7 The design loop — goal, prefixes and supervision signal|§7.7]], additions to [[#7.5 Off-policy distillation and exposure bias|§7.5]]–[[#7.6 On-policy distillation|§7.6]], and [[#8. Inference-Time Compression|§8]] come from your Notability [[ATML Lec 24.pdf|Lecture 24]] (11 pages), and [[#9. Compressing the KV Cache|§9]]–[[#10. Speculative Decoding|§10]] from your Notability [[ATML Lec 25.pdf|Lecture 25]] (13 pages) and [[ATML Lec 26.pdf|Lecture 26]] (4 pages, the end of speculative decoding). Where two sets differ, both readings are given, and where one set captured something better it is used. All figures are redrawn in TikZ from your notes, except two reused from the ML Systems notes.

> [!warning] Notation in this lecture
> Here $D$ is the **number of parameters** and $N$ the **number of training samples**. [[ATML_Lecture_7 - LLM Foundations#5. Scaling Laws|Lecture 7's scaling laws]] use the opposite letters ($N$ for parameters, $D$ for data). This note keeps your class notation.

## Topic Inventory

- 1. Why Compress a Model
  - 1.1 The model and its size
  - 1.2 The generalization gap
  - 1.3 Double descent
  - 1.4 Compute and memory grow with size
- 2. Compression as Rate–Distortion
  - 2.1 Rate and distortion
  - 2.2 A layer-level proxy for distortion
  - 2.3 The rate–distortion objective
  - 2.4 Four families of compression
  - 2.5 The information bottleneck
- 3. Pruning
  - 3.1 Masks, sparsity and density
  - 3.2 Pruning as constrained optimization
  - 3.3 How to group weights
  - 3.4 How to score groups
  - 3.5 Activation-aware pruning (Wanda)
  - 3.6 When to prune
  - 3.7 The Lottery Ticket Hypothesis
- 4. Quantization
  - 4.1 Mapping reals to integers
  - 4.2 Scale, zero-point and levels
  - 4.3 Asymmetric quantization
  - 4.4 Symmetric quantization
  - 4.5 What quantization touches, and integer arithmetic
  - 4.6 Quantize and dequantize along the network
  - 4.7 When to quantize — QAT and the straight-through estimator
  - 4.8 Post-training quantization and activation awareness
  - 4.9 When quantization struggles — the outlier problem
  - 4.10 Mixed precision, combining methods, and architecture search
- 5. Low-Rank Approximation
  - 5.1 Replacing W by two thin matrices
  - 5.2 More rank from the same parameters — the Hadamard product
  - 5.3 LoRA, LoHa and other variants
- 6. Knowledge Distillation
  - 6.1 Teacher, student and the undistilled baseline
  - 6.2 Logit matching and the combined loss
  - 6.3 Why the ρ² factor — distillation becomes logit MSE
  - 6.4 Hard labels vs soft labels
  - 6.5 Strict vs lenient teacher
  - 6.6 Shaping the teacher's distribution — temperature and label smoothing
  - 6.7 The accuracy gap and dark knowledge
  - 6.8 Decoupled knowledge distillation (DKD)
  - 6.9 Gradient conflict between the CE and KD terms
  - 6.10 Resolving the conflict — gradient harmonization and momentum
  - 6.11 Why logits lose structure — the task head
  - 6.12 FitNets — feature-level distillation
  - 6.13 Contrastive Representation Distillation (CRD)
  - 6.14 Adversarial distillation and other divergences
  - 6.15 What knowledge gets distilled?
- 7. Distillation for LLMs
  - 7.1 How LLM distillation differs from classical KD
  - 7.2 Token-level or sequence-level knowledge
  - 7.3 Forward vs reverse KL — where the student puts its mass
  - 7.4 Which prefix does the student see?
  - 7.5 Off-policy distillation and exposure bias
  - 7.6 On-policy distillation
  - 7.7 The design loop — goal, prefixes and supervision signal
  - 7.8 When to use LLM distillation
- 8. Inference-Time Compression
  - 8.1 Prefill and decode
  - 8.2 Time to first token
  - 8.3 Time per output token
  - 8.4 Worked example — where the bytes go
  - 8.5 Three ways to speed up decoding
- 9. Compressing the KV Cache
  - 9.1 Attention maps
  - 9.2 Four patterns, and why attention is sparse
  - 9.3 Eviction
  - 9.4 Selection with page summaries — Quest
  - 9.5 Selection by clustering keys
  - 9.6 Eviction then selection, at prefill and at decode
  - 9.7 Sharing — linear attention
  - 9.8 Compression — shrink the input
- 10. Speculative Decoding
  - 10.1 Why one token per pass is wasteful
  - 10.2 Draft and verify
  - 10.3 The acceptance rule
  - 10.4 Worked example — where the draft stops
  - 10.5 Training the drafter
  - 10.6 Bottlenecks, EAGLE and DUET
- Numerical Problems
- Formula Summary Sheet
- Summary

---

## Concept Map

![[03 - Attachments/ATML_L13_concept.svg|720]]

*Concept map of this lecture: why models are expensive ([[#1. Why Compress a Model|§1]]) and the rate–distortion view ([[#2. Compression as Rate–Distortion|§2]]) lead to four compression families; quantization also cuts inference bytes, and the inference cost model ([[#8. Inference-Time Compression|§8]]) leads to KV-cache compression ([[#9. Compressing the KV Cache|§9]]) and speculative decoding ([[#10. Speculative Decoding|§10]]), whose drafter is trained by LLM distillation ([[#7. Distillation for LLMs|§7]]).*

---

## 1. Why Compress a Model

### 1.1 The model and its size

The model is the usual pipeline of [[ATML_Lecture_1 - Representation and Generalization Theory#2.1 Pipeline Components and Naming|Lecture 1 §2.1]]: an encoder with parameters $\theta$ maps the input $x$ to a representation $z$, and a task head maps $z$ to the prediction $y$. All the parameters are stacked into one vector, $\theta \in \mathbb R^{D \times 1}$, so $D$ is the parameter count.

![[03 - Attachments/ATML_L13_setup.svg|640]]

*(a) The model whose size $D$ we want to cut. (b) The layer-level comparison used to measure the damage ([[#2.2 A layer-level proxy for distortion|§2.2]]).*

As $D$ grows, three things happen, and each is a reason to compress: the generalization gap behaves in a surprising way ([[#1.2 The generalization gap|§1.2]]–[[#1.3 Double descent|1.3]]), and compute and memory both grow ([[#1.4 Compute and memory grow with size|§1.4]]).

### 1.2 The generalization gap

The **generalization gap** is the difference between the loss on the whole data distribution and the loss on the training set:

$$\Delta = \underbrace{\mathbb E_{P(x, y)}\big[\ell(f_\theta(x), y)\big]}_{\text{actual risk}} \;-\; \underbrace{\frac1N\sum_{i=1}^{N}\ell\big(f_\theta(x_i), y_i\big)}_{\text{empirical risk}}$$

The **actual risk** is the theoretical average loss over the population $P(x, y)$, which we cannot compute. The **empirical risk** is its estimate from the $N$ training samples, which is what training minimizes. A large $\Delta$ means the model fits the training set much better than new data. [[ATML_Lecture_1 - Representation and Generalization Theory#5.1 The IID Setting and the Generalization Bound|Lecture 1 §5.1]] bounded this gap by a complexity term; the classical reading is that more parameters mean more complexity and a larger gap.

The professor's notes write the same quantity compactly as $\Delta(\theta) = R(\theta) - \hat R(\theta)$, with $R(\theta)$ the **population risk** (the actual risk above) and $\hat R(\theta)$ the **empirical risk**. The symbols $R$ and $\hat R$ are used again in [[#2.1 Rate and distortion|§2.1]].

### 1.3 Double descent

The **double descent phenomenon** says the classical reading is only half the story.

![[03 - Attachments/ATML_L13_double_descent.svg|640]]

*Train (green) and test (red) loss against parameter count $D$, on a log scale. The test loss rises to a peak at $D \approx N$ and then falls again in the interpolation region.*

Reading the curve from left to right:
- **Under-parameterized ($D < N$).** The test loss first falls, then rises as the model starts **overfitting**. Here there are more equations (samples) than unknowns (parameters), and SGD (stochastic gradient descent) finds the **least-squares solution**, the best fit that cannot hit every point.
- **Interpolation point ($D \approx N$).** The model has just enough parameters to fit every training sample exactly. There is essentially one solution that does so, and it is forced to bend to the noise, so the test loss peaks.
- **Interpolation region ($D \gg N$).** The test loss falls again. Now the system $A\theta = y$ has more unknowns than equations, so it **has infinitely many solutions**. SGD started from small weights picks a particular one, the **minimum-norm solution**:
$$\hat x = A^{+}y$$
where $A^{+}$ is the **Moore–Penrose pseudo-inverse**; for a full-row-rank $A$, $A^{+} = A^\top(AA^\top)^{-1}$. *(Expanding on why this helps:)* among all the solutions that fit the data, the minimum-norm one is the smoothest, with the smallest weights, so it generalizes better than the forced fit at the peak. Adding parameters gives SGD more room to find such a solution.

The professor's sketch labels the three regions by $D$ against $N$: the **bias–variance trade-off** region ($D \ll N$, where the classical U-shaped test curve lives), the peak at $D \approx N$, and the **interpolation region** ($D \gg N$), with the training loss falling monotonically throughout.

Your notes mark CNNs and ViTs (Vision Transformers) as living in the region up to the interpolation point.

**Where compression fits.** Your notes mark two compression moves on the curve. A **deployed or trained model** sitting on the rising part, just before the peak, can be compressed back to the minimum of the first descent: fewer parameters and *lower* test loss. A model far out in the interpolation region can be compressed leftwards along the flat tail, losing many parameters for almost no change in loss. In both cases a smaller model need not be worse.

### 1.4 Compute and memory grow with size

The other two effects of a larger $D$ are costs:
- **FLOPs grow with $D$:** each forward pass does work proportional to the number of parameters, about $2D$ FLOPs per token, and training (forward plus backward) costs about $6D$ FLOPs per token, the professor's figure, as in [[ATML_Lecture_7 - LLM Foundations#5.3 Chinchilla laws|Lecture 7 §5.3]].
- **Storage and memory grow with $D$:** memory is needed to store the **weights**, the **activations** (intermediate outputs) and, during training, the **optimizer** states (Adam keeps two extra numbers per parameter).

Compression reduces these costs. The next section makes "how much cheaper" and "how much worse" precise.

The professor's notes list four memory costs that scale with $D$:

| Memory for | Size | Notes |
|---|---|---|
| ① weights | $D \times$ (bytes per weight) | e.g. 2 bytes in FP16 |
| ② activations stored for backpropagation | $\sum_\ell n_\ell \times B \times$ (bytes) | $n_\ell$ = activations per sample in layer $\ell$, $B$ = batch size |
| ③ optimizer state | Adam: $3D$ floats | the weights plus the two moment estimates $\vec m$, $\vec v$ per parameter |
| ④ KV cache | grows with the context length | at inference, [[#8.3 Time per output token\|§8.3]] |

**Weight memory in bytes.** With $b$ bits per parameter, the weights alone take

$$\text{weight memory} \approx \frac{D \times b}{8} \ \text{bytes}.$$

For a model with $D = 7$ billion parameters:

| Format | Bits per weight $b$ | Weight memory |
|---|---|---|
| FP32 | 32 | 28 GB |
| FP16 | 16 | 14 GB |
| INT8 | 8 | 7 GB |
| INT4 *(added)* | 4 | 3.5 GB |

Halving the bits halves the memory, which is exactly the factor quantization ([[#4. Quantization|§4]]) attacks.

---

## 2. Compression as Rate–Distortion

### 2.1 Rate and distortion

**Rate–distortion theory** measures a compressed model $\hat\theta$ with two numbers.

The **rate** is how many bits the model takes:

$$\text{Rate} = (\#\text{ non-zero parameters}) \times (\text{bits per parameter})$$

The **distortion** is how much worse the compressed model is:

$$\text{Distortion} = L(\hat\theta) - L(\theta)$$

the loss of the compressed model minus the loss of the original. It **should ideally be zero or negative**: negative is possible, as the left compression move of [[#1.3 Double descent|§1.3]] shows. *(Expanding on the name:)* rate–distortion theory comes from information theory ([[ATML_Lecture_2 - Information Theory and Divergences#3. Information Theory|Lecture 2 §3]]), where it asks how few bits can describe a signal within a given error.

The rate formula has two factors, and the compression families of [[#2.4 Four families of compression|§2.4]] differ in which one they cut.

The professor's notes give the same two quantities in symbols: the **rate** is approximated by the model's parameters, $D \times$ (bits per parameter), and the **distortion** is the increase in task loss, $R(\hat\theta) - R(\theta)$, with $\hat\theta$ the compressed and $\theta$ the original model and $R$ the risk of [[#1.2 The generalization gap|§1.2]].

### 2.2 A layer-level proxy for distortion

$L(\hat\theta)$ <mark style="background: #ABF7F7A6;">requires evaluating the whole compressed model on data, which is expensive to do for every candidate.</mark> So distortion is **approximated via a proxy measure**, layer by layer. For a linear layer (an MLP layer) with weight $W$, the original computes $Wx$ and the compressed one $\hat Wx$. <mark style="background: #FFF3A3A6;">The proxy is how far apart the two outputs are</mark>:

$$\big\lVert \hat Wx - Wx \big\rVert_F$$

where $\lVert\cdot\rVert_F$ is the **Frobenius norm**, the square root of the sum of squared entries (for a batch of inputs stacked as columns of $x$, the outputs are matrices). <mark style="background: #FFF3A3A6;">If every layer's output barely changes, the final loss barely changes.</mark>

The professor's notes use the squared version, $\lVert Wx - \hat Wx\rVert_F^2$, which ranks candidates the same way (squaring is monotone on non-negative numbers) and is easier to differentiate.

### 2.3 The rate–distortion objective

Compression chooses $\hat W$ to balance the two:

$$\boxed{\min_{\hat W}\; \text{Rate} + \beta\,(\text{Distortion})} \qquad\qquad \text{(1)}$$
^eq-1

where $\beta > 0$ sets the exchange rate: a large $\beta$ protects accuracy, a small $\beta$ favours a smaller model. Your notes link this to **information bottleneck theory**, the trade-off of [[ATML_Lecture_1 - Representation and Generalization Theory#3. Representation Theory — What Makes a Representation Good?|Lecture 1 §3]] and [[ATML_Lecture_2 - Information Theory and Divergences#3.5 Mutual Information|Lecture 2 §3.5]] between keeping what matters for the task and discarding everything else. There it is applied to the representation $z$; here it is applied to the weights.

The professor states the goal first as a constrained problem, $\min\ \text{Distortion}$ subject to a **rate budget**, and then writes [[#^eq-1|eq. (1)]] as the objective. The two are the same problem: $\beta$ plays the role of a Lagrange multiplier for the budget (see also [[#4.6 Quantize and dequantize along the network|§4.6]]).

### 2.4 Four families of compression

Four families solve [[#^eq-1|eq. (1)]]. They **differ in how they select $\hat W$**:

| Family | What it does to $W$ | Which part of the rate it cuts |
|---|---|---|
| **Pruning** ([[#3. Pruning\|§3]]) | sets many weights to exactly 0, $\lVert \hat W\rVert_0 \ll \lVert W\rVert_0$ | the number of non-zero parameters |
| **Quantization** ([[#4. Quantization\|§4]]) | stores each weight in fewer bits | the bits per parameter |
| **Low-rank approximation** ([[#5. Low-Rank Approximation\|§5]]) | replaces $W$ by a product $BA$ of two thin matrices | the parameter count |
| **Knowledge distillation** ([[#6. Knowledge Distillation\|§6]]), offline and online | trains a small student to imitate a large teacher | the parameter count, by changing the architecture |

Your [[ATML Lec 21.pdf|Lecture 21]] notes open with "model compression has 2 techniques" and treat pruning and quantization; [[ATML Lec 22 (2).pdf|Lecture 22]] finishes quantization and adds the other two. In short:
- **Low-rank approximation** writes $W \approx BA$ with $B \in \mathbb R^{d_o \times r}$, $A \in \mathbb R^{r \times d_i}$ and small $r$, cutting $d_od_i$ parameters to $r(d_o + d_i)$. It is the same factorization as [[ATML_Lecture_10 - Fine-Tuning#8.1 The low-rank update|LoRA in Lecture 10 §8.1]], applied to the weight itself instead of to its update.
- **Knowledge distillation** trains the student on the teacher's output distribution, the loss of [[ATML_Lecture_10 - Fine-Tuning#3.5 Distillation-based fine-tuning|Lecture 10 §3.5]]. *(Expanding on offline vs online:)* offline distillation trains the teacher first and then the student; online distillation trains both together.

The professor's notes add a fifth idea, at the level of representations: the **information bottleneck**, one example of the rate–distortion trade-off, which [[#2.5 The information bottleneck|§2.5]] gives in full.

### 2.5 The information bottleneck

The **information bottleneck (IB) principle** is the rate–distortion trade-off applied to a representation $Z$ of the input $X$ that is used to predict $Y$ (the pipeline $x \to \theta \to z \to y$ of [[#1.1 The model and its size|§1.1]]). It looks for the encoder $p(z \mid x)$ that solves

$$\boxed{Z^* = \arg\min_{p(z \mid x)}\; I(X; Z) - \beta\, I(Y; Z)}, \qquad \beta > 0, \qquad\qquad\text{(1a)}$$
^eq-1a

where $I(\cdot\,;\cdot)$ is the **mutual information** of [[ATML_Lecture_2 - Information Theory and Divergences#3.5 Mutual Information|Lecture 2 §3.5]]. The two terms pull in opposite directions:
- minimizing $I(X; Z)$ means **forgetting everything about $X$ except the minimum needed to predict $Y$**: this is the rate, the number of bits $Z$ keeps about the input;
- maximizing $I(Y; Z)$ means **keeping as much information in $Z$ about $Y$ as there was in $X$ (at least)**: this is the negative distortion, since $I(Y; Z) \le I(Y; X)$ by the data-processing inequality.

$\beta$ sets the exchange rate, as in [[#^eq-1|eq. (1)]]. The professor plots training as a path in the **information plane**, $I(Y; Z)$ against $I(X; Z)$:

![[03 - Attachments/ATML_L13_ib_plane.svg|720]]

*The information plane of [[#^eq-1a|eq. (1a)]]. Phase I (fitting): both informations rise as the representation learns the data. Phase II (compression): $I(X; Z)$ falls while $I(Y; Z)$ keeps rising, so irrelevant detail is discarded. Phase III (overfitting): both fall.*

| Phase | $I(Y; Z)$ | $I(X; Z)$ | Meaning |
|---|---|---|---|
| ① fitting | $\uparrow$ | $\uparrow$ | the representation absorbs information about the input, including what predicts $Y$ |
| ② compression | $\uparrow$ | $\downarrow$ | it drops input detail that does not help predict $Y$ |
| ③ overfitting | $\downarrow$ | $\downarrow$ | the professor's label: it keeps losing information, now including information about $Y$ |

*(Expanding on this: the fitting-then-compression picture is from Shwartz-Ziv and Tishby (2017); whether deep networks always show a compression phase is debated, and it depends on the activation function and on how mutual information is estimated. The IB link to compression is that a smaller, compressed model is a smaller $I(X; Z)$ budget.)*

---

## 3. Pruning

### 3.1 Masks, sparsity and density

Pruning removes weights by multiplying the weight matrix elementwise by a **mask** $M$ of zeros and ones:

$$\hat W = W \odot M$$

where $\odot$ is the elementwise (Hadamard) product. A 1 keeps a weight and a 0 removes it.

![[03 - Attachments/ATML_L13_mask.svg|560]]

*A $4\times4$ mask keeps 9 of 16 weights.*

> [!note] Mask entries
> Your notes write $M \in [0, 1]$. The professor's notes settle it: the mask is binary, $M^{(\ell)} \in \{0, 1\}$, of the same size as $W^{(\ell)}$, since each weight is either kept or removed. A mask with values in between would rescale weights rather than prune them.

The number of weights kept is counted with the **$\ell_0$ "norm"**, $\lVert W\rVert_0$, the number of non-zero entries. Pruning looks for $\hat W$ with

$$\lVert \hat W\rVert_0 \ll \lVert W\rVert_0$$

The amount of pruning is described by two fractions that sum to 1. With $D$ the total number of parameters:

$$\alpha = \text{sparsity} = \frac{\#\text{ parameters removed}}{D}, \qquad 1 - \alpha = \text{density} = \frac{\#\text{ parameters retained}}{D}$$

Both lie in $[0, 1]$ and can be written as percentages; your example has sparsity $\alpha = 90\%$ and density $1 - \alpha = 10\%$, the actual ratio of parameters kept.

The professor's notes define it directly through the $\ell_0$ count, with $\hat\theta$ the pruned and $\theta$ the original parameters:

$$\alpha = 1 - \frac{\lVert\hat\theta\rVert_0}{\lVert\theta\rVert_0} = \frac{\#\text{ pruned}}{D}, \qquad \text{density} = 1 - \alpha,$$

so $\alpha = 0.9$ means 90% removed and 10% kept.

> [!note] Resolved by the professor's notes
> Your class notes defined $\alpha$ as "# of parameters retained / total" and also called $1 - \alpha$ "# of parameters retained". The professor's definition above confirms the reading used here: $\alpha$ is the fraction **removed**.

### 3.2 Pruning as constrained optimization

With masks $M^{(\ell)}$ for each layer $\ell$, pruning is the problem

$$\boxed{\min_{\{M^{(\ell)}\},\, W}\; \mathbb E_{P(x, y)}\Big[L\big(f_{\hat W}(x), y\big)\Big] \quad \text{s.t.} \quad \hat W = W \odot M, \quad \sum_\ell \big\lVert M^{(\ell)}\big\rVert_0 \le (1 - \alpha)\sum_\ell \big\lVert W^{(\ell)}\big\rVert_0} \qquad\qquad \text{(2)}$$
^eq-2

The objective is the usual expected loss (your notes assume a supervised task), now computed with the masked weights. The constraint says the masks together keep at most a fraction $1 - \alpha$ of the weights. [[#Numerical Problems|Problems 1–3]] work through it.

**The problem is NP-hard.** Choosing which $(1-\alpha)D$ of the $D$ weights to keep means searching over

$$\binom{D}{(1-\alpha)D}$$

possible masks, and no algorithm is known that finds the best one in polynomial time. *(Expanding on the size:)* even $D = 100$ at $\alpha = 0.9$ gives $\binom{100}{10} \approx 1.7\times10^{13}$ masks; a real network has billions of weights.

So pruning is **approximated with a two-step process**:
1. **identify groups** of weights that could be pruned together;
2. **score each group** and **discard the groups with the lowest score**.

This raises three questions, answered in [[#3.3 How to group weights|§3.3]]–[[#3.6 When to prune|3.6]]: how to group, how to score, and when to prune.

### 3.3 How to group weights

**Unstructured pruning** makes **every individual weight its own group**. It is **simple and was widely used before LLMs**, and the professor notes it gives the **highest flexibility and accuracy at a given $\alpha$**, but the zeros form **no pattern that a GPU can exploit**: storage goes down, latency does not. It reaches high sparsity with little loss, but the zeros are scattered, so the matrix keeps its shape and standard hardware gets little speed-up without special sparse kernels.

**Structured pruning** groups weights along the network's structure. A group can be a whole **row or column** of a weight matrix, a **filter**, a **channel**, an **attention head** or an **entire layer**; in a CNN (convolutional neural network), a group is typically a filter, a layer or a channel: removing a filter deletes a whole slice of the weight tensor, so the layer becomes genuinely smaller and runs faster on ordinary hardware. The cost is that whole filters are a coarser choice, so the same sparsity usually loses more accuracy: in the professor's words, the speed-up is real but accuracy goes down.

![[03 - Attachments/ATML_L13_grouping.svg|720]]

*(a) Unstructured: individual weights removed anywhere. (b) Structured: one whole filter removed. (c) Layer-wise: the global sparsity split into one budget per layer.*

**Layer-wise grouping (sparsity).** Instead of one global ranking, a **scheme** divides the overall sparsity $\alpha$ into per-layer sparsities $\alpha_1, \alpha_2, \dots, \alpha_L$. Then $\alpha_1$ is used to prune layer 1, $\alpha_2$ to prune layer 2, and so on, and the pruning inside each layer can be structured or unstructured. The professor's notes add that the per-layer $\alpha_\ell$ are set **uniformly or by sensitivity**, and that the pruning inside each layer is **usually unstructured**. *(Expanding on why:)* layers differ in how much they tolerate pruning; the first and last layers are usually more sensitive, so a scheme can prune them less.

> [!warning] Possible source inconsistency
> Your notes write the condition as $\sum_\ell \alpha_\ell = \alpha$. Sparsities are fractions, so they do not add up across layers. The overall sparsity is the parameter-weighted average, $\sum_\ell \frac{D_\ell}{D}\alpha_\ell = \alpha$, where $D_\ell$ is layer $\ell$'s parameter count ([[#Numerical Problems|Problem 3]]).

### 3.4 How to score groups

The score estimates how much the loss would suffer if a group were removed. Removing a weight $\theta_j$ means setting it to 0, a change of $\delta\theta_j = -\theta_j$. The professor's notes write the second-order Taylor expansion of the loss for a weight change $\delta$, with $g = \nabla L(\theta)$ and $H$ the Hessian,

$$L(\theta + \delta) \approx L(\theta) + g^\top\delta + \tfrac12\,\delta^\top H\,\delta,$$

and for removing a single weight this gives

$$\Delta L \approx \frac{\partial L}{\partial\theta_j}\,\delta\theta_j + \frac12 H_{jj}\,\delta\theta_j^2 = -\frac{\partial L}{\partial\theta_j}\,\theta_j + \frac12 H_{jj}\,\theta_j^2$$

where $H_{jj} = \partial^2 L/\partial\theta_j^2$ is a diagonal entry of the **Hessian**, the matrix of second derivatives. Keeping zero, one or two terms gives the three orders of scoring.

**Zero-order scoring (magnitude).** Use the weight alone: the score is $\lvert\theta_{ij}\rvert$, and the **lower it is, the lower the score**. For a group, sum the magnitudes in the unstructured case, or use the squared norm $\lVert\theta_j\rVert_2^2$ of the group (e.g. a filter) in the structured case. It ignores the loss entirely: a small weight is assumed to matter little. The professor writes the group version as the norm $s_j = \lVert\theta_j\rVert_2$ (the square ranks groups identically) and names its failure: magnitude scoring **fails when the input scale differs across neurons**, because a small weight on a large input can matter more than a large weight on a small one. [[#3.5 Activation-aware pruning (Wanda)|§3.5]] fixes exactly this.

**First-order scoring.** **Bring in the loss** through its gradient:

$$\text{score}_{ij} = \Big\lvert \frac{\partial L}{\partial\theta_{ij}}\cdot\theta_{ij}\Big\rvert$$

The gradient measures the **sensitivity of the loss with respect to $\theta_{ij}$**, so the product estimates the first-order change in loss from removing the weight. This is the score of **SNIP** (Single-shot Network Pruning based on connection sensitivity, Lee et al., 2019). A related group score is the **gradient norm** $\lVert \partial L/\partial\theta_j\rVert_2$.

**Second-order scoring.** At a well-trained minimum the gradient is close to zero, so the first-order term says little. The second-order term uses the curvature:

$$\text{score}_j = \frac12 H_{jj}\,\theta_j^2$$

**assuming a diagonal Hessian** (ignoring interactions between weights, which makes the Hessian affordable). $H_{jj}$ says **how sensitive the curvature of the loss is with respect to $\theta_j$**: a weight in a flat direction can move to 0 cheaply. **Lower sensitivity → remove it.** This is **Optimal Brain Damage** (LeCun et al., 1989). Your notes add a caveat: **curvature can be due to spurious things**, so a high $H_{jj}$ does not always mean the weight is important.

**Optimal Brain Surgeon** (Hassibi and Stork, 1993) goes one step further. It uses the full Hessian to **prune a weight and then adjust the remaining weights** to **recover** what was lost. *(Expanding on the adjustment:)* when weight $q$ is removed, the other weights move by $\delta\theta = -\frac{\theta_q}{[H^{-1}]_{qq}}H^{-1}e_q$, where $e_q$ is the $q$-th unit vector, and the loss increase is $\frac{\theta_q^2}{2[H^{-1}]_{qq}}$. Your notes say this will be studied in detail with **SparseGPT**, which applies the same idea layer by layer to LLMs.

| Order | Score | Uses | Weakness |
|---|---|---|---|
| Zero | $\lvert\theta_{ij}\rvert$, or $\lVert\theta_j\rVert_2^2$ per group | weights only | ignores the loss and the inputs |
| First | $\lvert(\partial L/\partial\theta_{ij})\,\theta_{ij}\rvert$ (SNIP) | gradient | gradient is near 0 at a minimum |
| Second | $\frac12 H_{jj}\theta_j^2$ (OBD); OBS also adjusts the rest | curvature | Hessian is expensive; curvature can be spurious |

### 3.5 Activation-aware pruning (Wanda)

All three scores of [[#3.4 How to score groups|§3.4]] look at the weights and the loss, but not at the **inputs** the weights multiply. Your notes show why that is a problem with a single neuron, **assuming no bias**:

![[03 - Attachments/ATML_L13_activation_aware.svg|420]]

*One neuron with two inputs. What reaches the next layer is $x_1\theta_1 + x_2\theta_2$, not the weights alone.*

1. If $\lvert\theta_1\rvert < \lvert\theta_2\rvert$, magnitude pruning removes $\theta_1$.
2. But if $\lvert x_1\rvert \gg \lvert x_2\rvert$, so that $\lvert x_1\theta_1\rvert \gg \lvert x_2\theta_2\rvert$, then $\theta_1$'s contribution to the **activation is much bigger**, and it is **propagated to later layers**. The right weight to prune is $\theta_2$.

**Activation-aware pruning** therefore scores each weight by its size times the size of its input. **Wanda** (Pruning by **W**eights **and a**ctivations, Sun et al., ICLR 2024) uses

$$\text{score}_{ij} = \lvert\theta_{ij}\rvert\cdot\lVert X_j\rVert_2$$

where $\lVert X_j\rVert_2$ is the norm of input feature $j$ over a small batch of calibration data. Your notes record that it **outperformed all of them** (the earlier scores). *(Expanding on why this matters for LLMs:)* LLMs have a few input features with very large activations, so magnitude alone prunes the wrong weights. Wanda needs no gradients and no retraining, only one forward pass to measure the activations.

### 3.6 When to prune

The third question is when pruning happens relative to training.

![[03 - Attachments/ATML_L13_when_to_prune.svg|560]]

*The three schedules. PAT is the most common.*

1. **PBT, pruning before training:** initialize the model to $\theta_0$, take a few mini-batches, compute the score of every weight, keep the top $(1 - \alpha)$ fraction and zero the others, then train the sparse network from scratch. SNIP ([[#3.4 How to score groups|§3.4]]) was designed for this: its gradient score can be computed at initialization from one batch.
2. **PDT, pruning during training:** initialize $\theta_0$, then jointly prune and train (alternating in a loop), and **fine-tune at the end** to recover accuracy.
3. **PAT, pruning after training (the most common):** $\theta_0 \to$ pre-train $\to$ prune $\to$ fine-tune. The pruning decision uses a fully trained network, which is when the scores of [[#3.4 How to score groups|§3.4]] are most reliable.

### 3.7 The Lottery Ticket Hypothesis

PBT asks whether a sparse network can be trained from the start. The **Lottery Ticket Hypothesis** (Frankle and Carbin, 2019) says yes, in a specific sense: **there exists a sparse network within a dense network that reaches as much accuracy as the full model**, when trained from the same initial weights.

The procedure that finds it loops over train, prune and **rewind**:

![[03 - Attachments/ATML_L13_lottery_ticket.svg|640]]

*Iterative magnitude pruning with rewinding. Each loop prunes more and restarts the survivors from their original initial values.*

1. Take a dense network $\theta_{\text{dense}}$ and **initialise** it to $\theta_0$ (Gaussian noise or another initialization scheme).
2. **Train** it to get $\theta$, reaching $X\%$ validation/test accuracy.
3. **Prune** to get $\hat\theta = \theta \odot M$. In your sketch only two connections survive.
4. **Rewind:** reset the surviving weights to **their initial values in $\theta_0$** ($\theta \to \theta_0$), keeping the mask.
5. **Train again**, and repeat. **At every loop, increase the sparsity** until the target $\alpha$ is reached (e.g. 97%).

The output of the loop is $\hat\theta$ at sparsity $\alpha$, with $Y\%$ accuracy. Usually $X\% \le Y\%$: the sparse ticket matches or beats the dense network, and only in rare cases is $X > Y$. The **lottery ticket** is the pair $(\theta_0, M)$: the initial values and the mask together. The rewinding step is essential: the same mask with fresh random weights does not train as well, so the "winning ticket" is a lucky combination of structure and starting values.

**The catch-22.** Finding the ticket requires training the dense network first:

$$\theta_{\text{Dense}} \longrightarrow \boxed{\text{Algorithm}} \longrightarrow \{\theta_0, M\}$$

Could an algorithm find the ticket in polynomial time *without* training the dense network? Your notes record that **none exists**, while the existence of tickets has been **shown empirically on every network** tried. So the hypothesis explains why large networks train well (they contain many lucky sub-networks), but it does not yet give a cheaper way to train.

Your notes add that it was the **first result that let people think about mechanistic interpretability**: if a small sub-network does the work, one can ask what that sub-network computes.

The professor's notes state the hypothesis as: **a dense model contains a highly sparse sub-network that can achieve even better performance than the original dense model**, trained from the same initialization. The **winning ticket** is $(\theta_0, M)$; its existence is proven empirically, but **no algorithm exists to get it given $\theta_0$ and the dense model** without the train–prune–rewind loop. **Playing the lottery** is the search for a binary mask $M$ such that $(\theta_0, M)$ is a winning ticket.

> [!warning] Possible source inconsistency
> The professor's notes write the mask constraint as $\lVert M\rVert_0 \le \alpha$. With $\alpha$ the sparsity of [[#3.1 Masks, sparsity and density|§3.1]] the constraint is $\lVert M\rVert_0 \le (1 - \alpha)D$, the number of weights kept, as in [[#^eq-2|eq. (2)]].

---

## 4. Quantization

Pruning cut the number of non-zero parameters. **Quantization**, the second method, cuts the other factor of the rate ([[#2.1 Rate and distortion|§2.1]]): the bits per parameter.

### 4.1 Mapping reals to integers

**Quantization** is the process of constraining a continuous-valued input to a discrete set. Here it replaces real numbers (32- or 16-bit floats) with integers of $b$ bits; **linear quantization** assumes every weight is to become an integer by an **affine mapping**. It defines a mapping $T$ from the real line to the integers that sends each point $A, B, C$ to $A', B', C'$:

![[03 - Attachments/ATML_L13_quant_map.svg|560]]

*(a) An affine map keeps ratios of distances. (b) The real range $[x_{\min}, x_{\max}]$ mapped onto $2^b$ integer levels, spaced by the scale $s$.*

$T$ is an **affine transformation** (a scaling plus a shift). If $A$, $B$, $C$ are three collinear points, their images $A'$, $B'$, $C'$ are also collinear, and ratios of distances along the line are preserved:

$$\frac{CA}{BA} = \frac{C'A'}{B'A'}$$

Using $T$ one defines **linear quantization** $\mathbb R \to \mathbb Z$, real to integer. Your notes' example sends $-3.82 \mapsto -2$.

> [!note] The $-3.82$ example
> Plain rounding would give $-4$. The value $-2$ comes from first dividing by a scale, e.g. $s = 2$: $\text{round}(-3.82/2) = \text{round}(-1.91) = -2$. [[#4.2 Scale, zero-point and levels|§4.2]] makes the scale explicit.

### 4.2 Scale, zero-point and levels

The real values $x \in \mathbb R$ are **given**: weights, activations, neuron biases, etc. They range from $x_{\min}$ to $x_{\max}$. The integers $q \in \mathbb Z$, from $q_{\min}$ to $q_{\max}$, are **unknown and have to be found**.

**Levels.** The number of integer levels depends on how many bits $b$ are used: $2^b$ levels. The range depends on the integer type:

| Type | Range | $b = 8$ |
|---|---|---|
| signed | $[-2^{b-1},\ 2^{b-1} - 1]$ | int8: $[-128, 127]$ |
| unsigned | $[0,\ 2^b - 1]$ | uint8: $[0, 255]$ |

Your notes write int8 as $[-128, 128]$; the top value is $127$, since $-128$ to $127$ is exactly $2^8 = 256$ levels.

**Quantizing.** Each real $x$ is mapped to

$$\boxed{q = \operatorname{clip}\Big(\text{round}\Big(\frac{x}{s}\Big) + z,\; q_{\min},\; q_{\max}\Big)} \qquad\qquad \text{(3)}$$
^eq-3

with two parameters to find:
- the **scale** $s > 0$, a real number, the step size: it answers "how many real units does one integer step have?";
- the **zero-point** (zero-offset) $z \in \mathbb Z$, the integer that represents the real 0, chosen so that real zero lands near (here exactly on) an integer. It lets the integer range be placed anywhere relative to 0.

$\text{round}(\cdot)$, written $\lfloor\cdot\rceil$ in the professor's notes, rounds to the nearest integer, and $\operatorname{clip}$ keeps the integer inside $[q_{\min}, q_{\max}]$. Your class notes wrote the formula without the clip; the professor's version includes it.

*(Expanding on the reverse map and clamping:)* the real value is recovered approximately by **dequantization**, $\hat x = s(q - z)$, and the error $x - \hat x$ is at most $s/2$ for values inside the range. Values outside $[x_{\min}, x_{\max}]$ are **clamped** to $q_{\min}$ or $q_{\max}$. A smaller $s$ means finer steps but a narrower range, so choosing the range is a trade-off between rounding error and clipping error.

The design choices are the number of bits and how to choose $(s, z)$. There are two standard ways to choose them.

### 4.3 Asymmetric quantization

**Asymmetric** quantization is used for **activations**, the outputs of neurons. Activations are often lopsided around 0: after a leaky ReLU, for example, the range has a long positive side and only a short negative one. The zero-point gives the flexibility to decide how many of the integer levels go to negatives.

![[03 - Attachments/ATML_L13_sym_asym.svg|600]]

*(a) A leaky-ReLU output has a lopsided range, so 0 maps to some integer $z$ near one end. (b) Weights are roughly centred, so the range is made symmetric and $z = 0$.*

Choose $s$ and $z$ so that the ends of the real range land exactly on the ends of the integer range. *(The derivation, which your notes ask for in full:)* without the rounding, [[#^eq-3|eq. (3)]] is the affine map $q = x/s + z$. Requiring $x_{\min} \mapsto q_{\min}$ and $x_{\max} \mapsto q_{\max}$ gives two equations:

$$q_{\min} = \frac{x_{\min}}{s} + z, \qquad q_{\max} = \frac{x_{\max}}{s} + z$$

Subtracting the first from the second eliminates $z$: $q_{\max} - q_{\min} = (x_{\max} - x_{\min})/s$, so

$$\boxed{s = \frac{x_{\max} - x_{\min}}{q_{\max} - q_{\min}}}$$

Substituting $s$ back into the first equation and rounding, since $z$ must be an integer:

$$\boxed{z = \text{round}\Big(q_{\min} - \frac{x_{\min}}{s}\Big)}$$

Rounding $z$ is what makes the real 0 map to an exact integer, so zeros (e.g. ReLU outputs, padding) are represented with no error.

The professor sets this up with $x \in [2, 10]$ and $q \in [0, 255]$ (uint8), requiring the two endpoints $x_{\min} \to q_{\min}$ and $x_{\max} \to q_{\max}$. *(Completing the example:)* $s = (10 - 2)/(255 - 0) = 0.03137$ and $z = \text{round}(0 - 2/0.03137) = \text{round}(-63.75) = -64$. The zero-point is negative because the real range does not contain 0 at all: the real 0 would map to the integer $-64$, outside the uint8 range, which is fine because no stored value is 0. $z$ is still an integer, so it is usually kept in a wider type such as int32 ([[#Numerical Problems|Problem 31]]).

### 4.4 Symmetric quantization

**Symmetric** quantization is used for **weights**, which are roughly centred on 0. It fixes the zero-point at 0 and makes the range symmetric:

$$\boxed{z = 0, \qquad s = \frac{\max\big(\lvert x_{\min}\rvert, \lvert x_{\max}\rvert\big)}{q_{\max}}}$$

*(The professor's derivation:)* with $z = 0$ the integer range is symmetric around 0, so take $a = \max(\lvert x_{\min}\rvert, \lvert x_{\max}\rvert)$ and the effective real interval $[-a, a]$. Then $q_{\max}$ should represent $x = a$, and since $\hat x = sq$ when $z = 0$, $a = s\,q_{\max}$, which gives $s = a/q_{\max}$. The larger of the two ends sets the scale, so the whole range $[-\max\lvert x\rvert, \max\lvert x\rvert]$ fits. The cost is that if the values are lopsided, part of the integer range on the shorter side is never used ([[#Numerical Problems|Problem 7]]). The benefit is that $z = 0$ removes the zero-point terms from the integer arithmetic of [[#4.5 What quantization touches, and integer arithmetic|§4.5]], which makes weight matrix multiplication cheaper.

| | Asymmetric ([[#4.3 Asymmetric quantization\|§4.3]]) | Symmetric ([[#4.4 Symmetric quantization\|§4.4]]) |
|---|---|---|
| Used for | activations | weights |
| Zero-point | $z = \text{round}(q_{\min} - x_{\min}/s)$ | $z = 0$ |
| Scale | $(x_{\max} - x_{\min})/(q_{\max} - q_{\min})$ | $\max(\lvert x_{\min}\rvert, \lvert x_{\max}\rvert)/q_{\max}$ |
| Fits lopsided ranges | yes | wastes levels |

### 4.5 What quantization touches, and integer arithmetic

The two methods differ in scope. **Pruning only touches the weights. Quantization touches the activations as well.** That is why [[#4.3 Asymmetric quantization|§4.3]] and [[#4.4 Symmetric quantization|§4.4]] need two rules.

Quantizing both is what allows **integer arithmetic**: nothing has to be done in floating point, and the only arithmetic is the matrix multiplication, done on integers. *(Expanding on why the scales can be pulled out:)* with symmetric weights ($z_w = 0$) and, for simplicity, a zero-point-free activation, $W \approx s_w Q_w$ and $x \approx s_x q_x$, so

$$Wx \approx s_w s_x\,(Q_w q_x)$$

The product $Q_wq_x$ is an integer matrix multiplication, which hardware does much faster and with less energy than floating point, and the two scales are applied once at the end. A non-zero activation zero-point adds a correction term that can be precomputed.

**The full integer matrix multiplication.** The professor's notes derive the general case. Take $Y = XW$ with $X \in \mathbb R^{M\times K}$ and $W \in \mathbb R^{K\times N}$, so $Y_{ij} = \sum_{k=1}^{K}X_{ik}W_{kj}$, a sum of floating-point products. Quantize both with their own scales and zero-points, $X \approx s_x(Q_x - z_x)$ and $W \approx s_w(Q_w - z_w)$. Substituting and expanding the product entry by entry,

$$Y_{ij} \approx s_xs_w\sum_{k=1}^{K}\big(Q_{x,ik} - z_x\big)\big(Q_{w,kj} - z_w\big) = s_xs_w\Big[\sum_kQ_{x,ik}Q_{w,kj} - z_w\sum_kQ_{x,ik} - z_x\sum_kQ_{w,kj} + Kz_xz_w\Big],$$

which in matrix form, with $\mathbf 1$ an all-ones matrix of the right size, is

$$\boxed{Y \approx s_xs_w\big[\,Q_xQ_w - z_w\,Q_x\mathbf 1 - z_x\,\mathbf 1Q_w + K z_xz_w\,\mathbf 1\,\big]} \qquad\qquad\text{(3a)}$$
^eq-3a

The first term is a **standard integer GEMM** (general matrix multiplication). The others are **compensation terms due to the zero-points**: $Q_x\mathbf 1$ is a row sum of the activations, $\mathbf 1Q_w$ a column sum of the weights (fixed after training, so precomputed), and $Kz_xz_w$ a constant, with $K$ the shared inner dimension. For a layer with a bias, $\hat Y = \Theta X + b$, the weight-only and constant terms are **precomputed and fused into the bias**, giving a new bias $\beta$. **For symmetric quantization** ($z_x = z_w = 0$) every compensation term vanishes:

$$Y \approx s_xs_w\,(Q_xQ_w).$$

**Integer output.** The next layer wants integers too, so the output is **requantized** with its own $(s_y, z_y)$: $Q_Y = \operatorname{clip}\big(\lfloor\hat Y/s_y\rceil + z_y\big)$. With the bias fused,

$$Q_Y \approx \frac{s_\theta s_x}{s_y}\,(Q_\theta \otimes Q_x) + \beta,$$

where $\otimes$ is the integer matrix product of the professor's notes. **Hardware kernels implement this whole thing in integers**: an integer GEMM, an integer add of $\beta$, and one fixed-point rescale by $s_\theta s_x/s_y$.

**Where the saving comes from.** A product of an $M\times K$ and a $K\times N$ matrix costs about $2MNK$ operations either way: $2MNK$ floating-point operations in FP16, or $2MNK$ integer operations in INT8. So

$$\text{compute cost} \approx (\#\text{ operations}) \times (\text{cost per operation}).$$

Quantization reduces the **cost of each operation**, not the total number of operations: the memory footprint goes down and the arithmetic throughput goes up. Pruning is the method that attacks the number of operations. [[#Numerical Problems|Problem 32]] checks the expansion on numbers.

### 4.6 Quantize and dequantize along the network

[[ATML Lec 22 (2).pdf|Lecture 22]] restates the goal before going further: **pruning reduces the number of parameters, quantization reduces the number of bits per parameter**, for example FP32 → INT8. Both shrink the rate of [[#2.1 Rate and distortion|§2.1]], which your notes now read as a cost:

$$\text{Rate} \;\approx\; \text{compute cost} \;\approx\; (\#\text{ params}) \times (\#\text{ bits per param}).$$

The task is to **minimize the rate given a level of distortion**. This is the constrained form of [[#^eq-1|eq. (1)]]: fix how much distortion you will accept and make the rate as small as possible; $\beta$ in [[#^eq-1|eq. (1)]] is the Lagrange multiplier that turns this constraint into a penalty.

Quantization is then two operations, labelled (A) and (B) in your notes:
- **(A) Quantize:** find $(s, z)$ such that $q = \text{round}(x/s) + z$, [[#^eq-3|eq. (3)]]. This happens in the forward pass and is what makes it fast.
- **(B) Dequantize:** given $q$, $s$ and $z$, recover $\hat x = s(q - z)$ ([[#4.2 Scale, zero-point and levels|§4.2]]).

Both apply to every layer: **we quantize both weights and activations** ([[#4.5 What quantization touches, and integer arithmetic|§4.5]]). The number-line picture of (A) and (B), with $2^b$ levels between $q_{\min}$ and $q_{\max}$, is [[#4.1 Mapping reals to integers|§4.1]]'s figure, and the asymmetric and symmetric ranges are [[#4.3 Asymmetric quantization|§4.3]]–[[#4.4 Symmetric quantization|§4.4]].

![[03 - Attachments/ATML_L13_quant_pipeline.svg|760]]

*Integer weights and activations flow through the layers (A); before the LM head they are dequantized back to real numbers (B), so the softmax works on real logits. Different attention heads may use different bit-widths.*

**Why dequantize at all?** Your notes answer: we have to dequantize in the **LM head**, because "we don't want quantization to meddle with the affair of softmax". *(Expanding on this:)* the softmax exponentiates the logits, so it is sensitive to their exact differences and scale; integers that still carry an unknown $s$ and $z$ are not logits. Dequantizing restores real-valued logits, so the output probabilities and the loss are computed in floating point.

**Granularity.** In an attention head the weights may go from FP16 to INT4, while another head might use a different bit-width; the choice can be made at the granularity of individual heads. The professor's notes give the same choice for the quantization parameters $(s, z)$:
1. **per-tensor:** a single pair $(s, z)$ for the whole tensor. It is the cheapest, but **outlier-sensitive**: one large value sets the scale for everything ([[#4.9 When quantization struggles — the outlier problem|§4.9]]);
2. **per-channel:** one $(s, z)$ per output channel, so $n$ pairs for $n$ output channels;
3. **per-group:** one $(s, z)$ per group of, e.g., 64 columns, the usual choice **for LLMs**.

Finer granularity costs a few extra stored scales but lets each group fit its own range.

![[03 - Attachments/ATML_L13_quant_granularity.svg|820]]

*(a) In $Y = \Theta X + B$ the activations, weights and bias are all quantized (float to int), dequantized when a real value is needed (int to float), and requantized (int32 accumulator to int8) for the next layer, so every operation in between is integer arithmetic. (b) The three granularities of $(s, z)$, one shade per pair. (c) INT4 has 16 levels, $-8$ to $7$; each real value is mapped by $\lfloor x/s\rceil + z$, and the zero-point that puts $x_{\min}$ on $-8$ is $z = \lfloor -8 - x_{\min}/s\rceil$.*

### 4.7 When to quantize — QAT and the straight-through estimator

Quantization can happen during training or after it, the same timing question [[#3.6 When to prune|§3.6]] asked for pruning. The first option is **QAT**, **Quantization-Aware Training** (your Notability notes write "Quantization Aware Tuning"; both names are used, since QAT is often a fine-tuning phase): the model is trained with quantization in the forward pass, so the weights learn to tolerate it.

**The problem.** Take the activations $H$ of some layer, quantize them to $\hat H$, and continue the forward pass to the loss:

![[03 - Attachments/ATML_L13_qat_ste.svg|720]]

*Forward: $H$ is rounded by the staircase quantizer to $\hat H$ and passed on to the loss. Backward: the staircase has zero slope, so the straight-through estimator (STE) replaces it with the identity and passes $\partial L/\partial \hat H$ straight to $H$.*

In your example $H = \begin{bmatrix}1.1 & 2.2\\ -1.7 & 3.6\end{bmatrix}$ becomes $\hat H = \begin{bmatrix}1 & 2\\ -2 & 2\end{bmatrix}$. The first three entries are plain rounding with $s = 1$; $3.6 \mapsto 2$ means the range is also clipped at $2$ (round to 4, then clamp to $q_{\max} = 2$).

To reach the gradient for $H$, and through it every earlier parameter, backpropagation needs the derivative of the quantizer. **The derivative does not work** at a staircase: it is 0 on every flat step and undefined at every jump, so the chain rule would pass back zero everywhere and nothing before the quantizer would learn.

The fix is the **straight-through estimator (STE)**: in the backward pass, pretend the quantizer was the identity,

$$\frac{\partial \hat H}{\partial H} := 1 \quad\Longrightarrow\quad \frac{\partial L}{\partial H} = \frac{\partial L}{\partial \hat H} \qquad\qquad\text{(4)}$$
^eq-4

so the gradient passes "straight through" the rounding. The forward pass still uses $\hat H$, so the loss sees the quantization error and training adapts to it. *(Expanding on this: the STE is from Bengio et al., 2013. A common variant passes gradient 1 only inside $[x_{\min}, x_{\max}]$ and 0 for clipped values such as the 3.6, since moving them slightly would not change $\hat H$.)*

The professor's notes describe QAT as **inserting quantizer and dequantizer nodes in the forward pass during training** and using STE-style gradients in the backpropagation; the **quantizer parameters $(s, z)$ are often learned during training** as well. *(Expanding on this: e.g. LSQ, Learned Step Size Quantization (Esser et al., 2020), treats $s$ as a trainable parameter with its own gradient.)* In the professor's example the backward pass carries the gradient matrix $\begin{bmatrix}0.1 & -0.1\\ -0.2 & 0.2\end{bmatrix}$ unchanged from $\hat H$ back to $H$.

### 4.8 Post-training quantization and activation awareness

The second option is **PTQ**, **Post-Training Quantization**: train in full precision, then quantize the finished model; the $(s, z)$ are **calibrated from data**, a small calibration set used to measure the activation ranges. The professor's examples are **GPTQ**, **AWQ** and **SmoothQuant**. *(Expanding on the two not described below: GPTQ (Frantar et al., 2023) quantizes the weights column by column and adjusts the not-yet-quantized columns to absorb the error, using second-order information as Optimal Brain Surgeon does ([[#3.4 How to score groups|§3.4]]); SmoothQuant (Xiao et al., 2023) moves the scale of activation outliers into the weights with a per-channel factor, so both become easy to quantize.)* It needs no retraining, which is why it is the usual choice for large LLMs, at the cost of more distortion at low bit-widths than QAT.

Your notes flag **activation-aware quantization** under PTQ to read about. *(Expanding on this:)* the best-known method is **AWQ** (Activation-aware Weight Quantization; Lin et al., 2024). It observes that a small fraction of weight channels, about 1%, matter most, and that they are found by the size of their **input activations**, not of the weights themselves. AWQ scales those channels up before quantizing so they lose less precision. This is the same insight as Wanda in pruning ([[#3.5 Activation-aware pruning (Wanda)|§3.5]]): a weight's importance is its size times the size of what it multiplies.

### 4.9 When quantization struggles — the outlier problem

Quantization targets bits per parameter. When will it fail, or struggle? Take the weights of one layer:

![[03 - Attachments/ATML_L13_outlier.svg|720]]

*One weight of $10^6$ among values in $[-1, 4]$ sets $x_{\max}$, so a single quantization step spans about $10^6/(2^b-1)$ and the other eleven weights all fall into the first step.*

The **scale would change**: $s$ is computed from $x_{\max}$ ([[#4.3 Asymmetric quantization|§4.3]]), so the single value $10^6$ stretches the step size until it **dominates all levels**. Most of the inputs sit in a tiny region near the bottom of the range, while $x_{\max}$ comes directly from the outlier. This is the **outlier problem**.

Your paper notes ask whether the outlier affects $z$ as well as $s$. It does for asymmetric quantization, because $z = \text{round}(q_{\min} - x_{\min}/s)$ depends on $s$: a huge $s$ shrinks $x_{\min}/s$ towards 0, so $z$ collapses towards $q_{\min}$ ([[#Numerical Problems|Problem 13]] works it through: $z$ goes from 51 to 0). For symmetric quantization $z = 0$ by design, so only $s$ is affected, but that is enough: with $s = 10^6/127$ every other weight rounds to $q = 0$.

*(Expanding on the usual fixes:)* clip the range below the outlier and accept a large error on that one value; keep outliers in higher precision (LLM.int8() keeps outlier feature dimensions in FP16); use finer granularity ([[#4.6 Quantize and dequantize along the network|§4.6]]) so the outlier only spoils its own group; or move the outlier's magnitude into the other operand before quantizing, as AWQ ([[#4.8 Post-training quantization and activation awareness|§4.8]]) and SmoothQuant do.

### 4.10 Mixed precision, combining methods, and architecture search

**Mixed precision.** We cannot use INT4 for all layers, as they have different sensitivities: some layers tolerate 4 bits, others lose too much. How to match the bits to the layers is, in your notes' words, an **open problem**, an active research question.

**Quantization vs pruning.** Your notes record the class's view that **quantization is much, much better than pruning**. *(Expanding on why:)* quantization keeps the matrix dense, so it maps directly onto integer hardware and gives a real speed-up and memory cut (8-bit is a 4× cut from FP32, often with little loss), while unstructured pruning rarely speeds anything up ([[#3.3 How to group weights|§3.3]]).

**Why not both?** Your paper notes ask why we can't use both pruning and quantization at a time. We can, and they cut different factors of the rate ([[#Numerical Problems|Problem 8]]); *Deep Compression* (Han et al., 2016) pruned, quantized and then entropy-coded weights. The difficulty is choosing the combination: for every layer or head, whether to prune, how much, and how many bits. The joint search space is huge.

That search is what **Network Architecture Search (NAS)** automates. *(The standard name is Neural Architecture Search.)* It searches over everything: bits per head, pruning or not. Your notes add to read about **NAS engines**, and that some models are deployed only with it on **edge devices** (phones, embedded boards) whose memory and latency budgets force such searches. *(Expanding on this:)* hardware-aware NAS adds the device's measured latency or memory to the search objective, which is [[#^eq-1|eq. (1)]] with rate measured on the actual hardware.

The professor's notes list the same two **open challenges**: **outliers** dominate the dynamic range and wreck low-bit quantizers ([[#4.9 When quantization struggles — the outlier problem|§4.9]]), and **mixed precision** uses different bit-widths across layers depending on their importance.

---

## 5. Low-Rank Approximation

Pruning and quantization keep $W$'s shape and change its entries. The third compression technique, which [[ATML Lec 22 (2).pdf|Lecture 22]] gives a quick mention, replaces the matrix itself with something smaller.

### 5.1 Replacing W by two thin matrices

Start from the LoRA picture of [[ATML_Lecture_10 - Fine-Tuning#8.1 The low-rank update|Lecture 10 §8.1]]: a frozen $W \in \mathbb R^{m\times n}$ with a parallel low-rank branch $\Delta W = BA$, $A \in \mathbb R^{r\times n}$, $B \in \mathbb R^{m\times r}$. For compression, **drop $W$** (remove it) and keep only the branch, so the layer computes $x \mapsto BAx$.

![[03 - Attachments/ATML_L13_lowrank.svg|720]]

*(a) Start from the LoRA layer and remove $W$. (b) What remains is $x \to A \to B$, a rank-$r$ layer. (c) Two rank-$r$ branches combined with a Hadamard (element-wise) product reach rank up to $r^2$.*

- **Rate:** $mn$ parameters become $r(m + n)$.
- **Capacity:** $r$ represents the capacity of the (low-rank) model: $\text{rank}(BA) \le r$. As $r$ goes up, memory goes up and capacity goes up.
- **Cost:** degradation, the distortion of [[#2.1 Rate and distortion|§2.1]], since $BA$ can only approximate $W$. *(Expanding on the best choice:)* for a fixed $r$, the approximation with the smallest $\lVert W - \hat W\rVert_F$ keeps the top $r$ singular values of $W$ (the Eckart–Young theorem), so a truncated SVD gives the starting $A$ and $B$.

> [!warning] Possible source inconsistency
> Your Notability notes write "increase rate at cost of distortion". Low-rank approximation **lowers** the rate (fewer parameters) and pays in distortion; the intended meaning is probably "increase compression".

### 5.2 More rank from the same parameters — the Hadamard product

Digging deeper into linear algebra gives a theorem:

> **The Hadamard product of two matrices of rank $\bar r$ has rank at most $\bar r^2$.**

*(The proof, which the notes state without:)* write $X = \sum_{a=1}^{\bar r} u_a v_a^\top$ and $Y = \sum_{b=1}^{\bar r} s_b t_b^\top$ as sums of rank-one terms. The Hadamard product multiplies entry by entry, and $(u v^\top)\odot(s t^\top) = (u\odot s)(v\odot t)^\top$, so

$$X \odot Y = \sum_{a=1}^{\bar r}\sum_{b=1}^{\bar r} (u_a\odot s_b)(v_a\odot t_b)^\top,$$

a sum of $\bar r^2$ rank-one matrices, hence rank at most $\bar r^2$. It is an upper bound; for generic matrices it is usually reached when $\bar r^2 \le \min(m, n)$.

How to combine this with $(B_1A_1)\odot(B_2A_2)$? Instead of one pair of matrices, use two rank-$r$ branches and multiply their outputs element-wise, $\hat W = (B_1A_1)\odot(B_2A_2)$ (panel (c)). This answers your notes' question, **how to get more rank with fewer parameters**:

| | Parameters | Maximum rank |
|---|---|---|
| One branch, rank $2r$ | $2r(m + n)$ | $2r$ |
| Two rank-$r$ branches, Hadamard | $2r(m + n)$ | $r^2$ |

For $r = 8$ the same budget gives rank 64 instead of 16. *(Expanding on the name: this is the low-rank Hadamard product of FedPara (Hyeon-Woo et al., 2022), also used as "LoHa" for fine-tuning.)*

### 5.3 LoRA, LoHa and other variants

The professor's notes present this family as **LoRA**, Low-Rank Adaptation (or Approximation): freeze the pretrained weights $\Theta \in \mathbb R^{m\times n}$ and introduce trainable rank-decomposition matrices, assuming the update is low-rank,

$$\Delta\Theta \approx BA, \qquad B \in \mathbb R^{m\times r},\ A \in \mathbb R^{r\times n},\ r \le \min(m, n),$$

with $r$ the rank of $\Delta\Theta$. The forward pass is

$$\boxed{O = \Theta x + b + \alpha_{\text{LoRA}}(BA)x}, \qquad\qquad\text{(4a)}$$
^eq-4a

where $\alpha_{\text{LoRA}}$ is the **merging ratio** (the professor writes $\alpha$; renamed here because $\alpha$ is sparsity in [[#3.1 Masks, sparsity and density|§3.1]]). In backpropagation $\Theta$ is frozen and only $B$ and $A$ carry gradients, so the trainable memory drops from $mn$ to $r(m + n)$. This is the LoRA of [[ATML_Lecture_10 - Fine-Tuning#8.1 The low-rank update|Lecture 10 §8.1]]; [[#5.1 Replacing W by two thin matrices|§5.1]] dropped $\Theta$ to use the same factorization for compression.

**Can we get a better rank with the same parameter count?** The professor's answer is **LoHa**, the Hadamard version of [[#5.2 More rank from the same parameters — the Hadamard product|§5.2]]:

$$\Delta\Theta_{\text{LoHa}} = (B_1A_1)\odot(B_2A_2), \qquad B_1, B_2 \in \mathbb R^{m\times\bar r},\ A_1, A_2 \in \mathbb R^{\bar r\times n}.$$

To compare at equal cost, set $\bar r = r/2$, with $r$ the rank of the LoRA it replaces. The parameter count is $2(m + n)\bar r = 2(m + n)\frac r2 = (m + n)r$, **the same as LoRA**, while by the theorem of [[#5.2 More rank from the same parameters — the Hadamard product|§5.2]] the effective rank is

$$\operatorname{rank}(\Delta\Theta_{\text{LoHa}}) \le \bar r^2 = \frac{r^2}{4}.$$

So the rank can go up to $r^2/4$, which exceeds $r$ for any $r > 4$: **more capacity with the same number of trainable parameters**. For $r = 16$, LoRA reaches rank 16 and LoHa up to 64 ([[#Numerical Problems|Problem 33]]).

Other variants also exist: **LoKr**, low-rank adaptation with a **Kronecker product**, and a variant with the **Khatri–Rao product** (the professor writes "LoKH"). *(Expanding on these: the Kronecker product $A \otimes B$ of an $m_1\times n_1$ and an $m_2\times n_2$ matrix is the $m_1m_2\times n_1n_2$ block matrix with blocks $a_{ij}B$, and $\operatorname{rank}(A\otimes B) = \operatorname{rank}(A)\operatorname{rank}(B)$, so two small factors give a large, possibly full-rank update; the Khatri–Rao product is the column-wise Kronecker product. Both are implemented, e.g., in the LyCORIS library.)*

---

## 6. Knowledge Distillation

Low-rank approximation still works inside the original architecture. Knowledge distillation drops that constraint: it trains a separate, much smaller network to behave like the large one. Your notes call it a fascinating new subject.

### 6.1 Teacher, student and the undistilled baseline

Take an image input $x$ for image classification. The **teacher** $T$ is a much bigger model (billions of parameters); the **student** $S$ is a much smaller one (thousands). Each produces logits, which a softmax (SM) with **temperature** $\rho$ turns into probabilities:

$$p_i = \frac{e^{v_i/\rho}}{\sum_j e^{v_j/\rho}} \ \text{(teacher, logits } v_i), \qquad q_i = \frac{e^{z_i/\rho}}{\sum_j e^{z_j/\rho}} \ \text{(student, logits } z_i).$$

$q_i$ says which class the student predicts. **$T$ remains frozen; $S$ is trained and used at inference.** That is the compression: the deployed model is $S$.

![[03 - Attachments/ATML_L13_kd_setup.svg|720]]

*The frozen teacher and the trained student see the same $x$; their temperature softmaxes give $p_i$ and $q_i$, compared by $L_{\text{DIST}}$, while the student also fits the true label through $L_{\text{CE}}$. Bottom: the undistilled baseline trains $S$ on $L_{\text{CE}}$ alone.*

The **undistilled student** is the baseline: the same small network trained on its own with the usual cross-entropy $L_{\text{CE}}$ against the labels. Distillation has to beat it to be worth anything.

The professor's notes write $v_i$ for the teacher's logit of class $i$, $z_i$ for the student's, $p_i$ for the teacher's probability and $q_i$ for the student's, as above. **The student has access to three things:** ① its own one-hot labels $y$ (hard labels), ② the teacher's prediction probabilities $p$ (soft labels), and ③ the teacher's temperature parameter $\rho$.

**How $\rho$ shapes the teacher.** With logits $v = (5, 1)$, $\rho = 1$ gives $p = (0.982, 0.017)$, and $\rho = 10$ gives $p = (0.6, 0.4)$. As $\rho$ increases, the teacher's output probabilities become more uniform, moving from a low-entropy peak on the target class to a high-entropy spread ([[#6.6 Shaping the teacher's distribution — temperature and label smoothing|§6.6]]).

### 6.2 Logit matching and the combined loss

**Logit matching** uses the KL divergence between the teacher's and the student's probabilities ([[ATML_Lecture_2 - Information Theory and Divergences#5.2 Forward KL Divergence|Lecture 2 §5.2]]), and trains the student on a combined loss:

$$\boxed{L_T = \lambda\,L_{\text{CE}} + (1-\lambda)\,L_{\text{DIST}}}, \qquad L_{\text{DIST}} = \rho^2\,\mathrm{KL}(p\,\Vert\,q) \qquad\qquad\text{(5)}$$
^eq-5

$\lambda \in [0, 1]$ controls how much the student relies on the true labels versus on the teacher's distribution.

The professor's notes write the same loss with the weights the other way round, $L_S = (1 - \lambda)L_{\text{CE}}(q, y) + \lambda L_{\text{DIST}}(q, p)$, and call this **logit-based KD**; the two forms are the same family with $\lambda \leftrightarrow 1 - \lambda$. They write the distillation term as $L_{\text{DIST}}(q, p) = \mathrm{KL}(p\Vert q) = -\rho^2\sum_{i=1}^{C}p_i\log q_i$ up to the teacher's entropy, which does not depend on the student, with $C$ the number of classes.

### 6.3 Why the ρ² factor — distillation becomes logit MSE

Your notes ask why the $\rho^2$, answer with $\partial L_{\text{DIST}}/\partial z_i \approx (z_i - v_i)$, and then ask what loss would have this derivative. *(The derivation below fills in the steps the notes skip.)*

The derivative of the cross-entropy $-\sum_j p_j \log q_j$ with respect to a student logit is $\tfrac1\rho(q_i - p_i)$: the usual softmax gradient, divided by $\rho$ because the logits enter as $z_i/\rho$. The teacher's entropy does not depend on $z$, so with the $\rho^2$ factor

$$\frac{\partial L_{\text{DIST}}}{\partial z_i} = \rho\,(q_i - p_i).$$

At high temperature $e^{z_i/\rho} \approx 1 + z_i/\rho$, so for $K$ classes and logits with zero mean (subtracting a constant from all logits does not change a softmax), $q_i \approx \tfrac1K(1 + z_i/\rho)$ and $p_i \approx \tfrac1K(1 + v_i/\rho)$. Substituting,

$$\frac{\partial L_{\text{DIST}}}{\partial z_i} \approx \rho\cdot\frac{z_i - v_i}{K\rho} = \frac{1}{K}(z_i - v_i).$$

This is the gradient of $\frac{1}{2K}\sum_i (z_i - v_i)^2$, the **MSE between logits**: at high temperature distillation **is logit matching**, which gives the method its name. The $\rho^2$ is there because without it the gradient would scale as $1/\rho^2$ and vanish as $\rho$ grows; with it, the distillation term keeps the same weight relative to $L_{\text{CE}}$ whatever temperature is chosen. *(These are Hinton et al.'s 2015 arguments.)*

### 6.4 Hard labels vs soft labels

Is there a better way to train the student than its own labels? Take three classes: $C_1$ cat $= [1, 0, 0]$, $C_2$ dog $= [0, 1, 0]$, and $C_3$ fox $= [0, 0, 1]$, where a fox looks similar to both a cat and a dog.

Give a cat image to both $T$ and $S$. The **hard label** (one-hot, hard-coded) puts 1 on cat and 0 elsewhere, and an undistilled student is trained on exactly that distribution. Nothing in it says that a dog is more similar to a cat than to a fox: every wrong class is equally wrong. The teacher's output after the softmax is a **soft label**: for the cat image, $(0.8, 0.1, 0.1)$; for a dog image, $(0.2, 0.6, 0.2)$ in your Notability notes or $(0.1, 0.6, 0.3)$ in the paper notes. Those small numbers carry the structure: which classes the teacher thinks are close. For the fox, whose arrow your notes leave blank, a good teacher would put noticeable mass on both cat and dog.

![[03 - Attachments/ATML_L13_kd_labels.svg|780]]

*(a) A hard label says nothing about similarity. (b) The teacher's soft labels for a cat and a dog image. (c) A strict teacher is nearly one-hot; a lenient one spreads probability. (d) Label smoothing moves $\varepsilon$ from the top class to the others.*

Do we need to make the soft labels equal to the hard labels? No: if the teacher output a one-hot vector, the KL term would **collapse** into the cross-entropy against the label (the teacher's entropy is 0), so it would carry **no information in terms of information theory** beyond what the label already gives ([[ATML_Lecture_2 - Information Theory and Divergences#3.3 Entropy as Average Information Content|Lecture 2 §3.3]]). **We want soft labels and a lenient teacher, because they provide structural similarity between classes.**

In the combined loss of [[#^eq-5|eq. (5)]] the two terms therefore carry different information. $L_{\text{CE}}$ uses the **hard labels** (one-hot encoded), which say only that $x \in$ class $i$, with $i$ the true class. $L_{\text{KD}}$ uses the teacher's **soft labels**, a full distribution, which also says how similar $x$ is to every other class, $\text{similarity}(x, c_j)$ for $j \ne i$.

The professor's notes give the same contrast:
- **Hard labels are orthogonal to each other**, so they cannot highlight the commonalities of different classes: cat and dog share four legs, one head and one tail, and a one-hot label hides it.
- **Soft labels act as regularizers:** they provide class-level similarity, which keeps the student from overfitting to the one-hot hard labels.
- The success of KD can be attributed to the output probability distribution over the **non-target classes**, which provides information on class relationships: a **relative similarity structure**.

### 6.5 Strict vs lenient teacher

A **strict teacher** is nearly one-hot: a sharp peak, entropy close to 0 (your paper notes: $T_1$ giving $0.8$ to one class). A **lenient teacher** spreads its probability: a wider curve, higher entropy ($T_2$ giving about $0.5$ to the top class). The lenient teacher is **preferred**, because it teaches **inter-class similarity**: it provides more information on the structure between classes.

There is a limit. A **very lenient** teacher outputs a pure uniform distribution, which is **bad**: uniform probabilities say every class is equally likely and carry no information either. The useful teacher sits between the two extremes.

The professor's notes call the two a **strict** teacher (overconfident, a sharp peak) and a **tolerant** teacher (spread out), and state that the tolerant one is better for KD.

### 6.6 Shaping the teacher's distribution — temperature and label smoothing

How do we make the teacher lenient? Two ways from class, out of hundreds of techniques:

1. **The temperature $\rho$** of the softmax ([[#6.1 Teacher, student and the undistilled baseline|§6.1]]). A larger $\rho$ divides all logits by more, shrinking their differences, so the distribution flattens; $\rho \to \infty$ gives the uniform distribution and $\rho \to 0$ the one-hot argmax. *(Your paper notes place "using SM temperature of student" next to the curves; in standard distillation the same $\rho$ is applied to both teacher and student, as in [[#^eq-5|eq. (5)]].)*
2. **LSR**, the **Label Smoothing Regularizer**. Take the teacher's distribution, e.g. $(0.05, 0.15, 0.8)$, take $\varepsilon$ off the top class, leaving $0.8 - \varepsilon$, and spread it over the others. *(Expanding on the standard form:)* label smoothing mixes a distribution $y$ with the uniform one, $y_{\text{LS}} = (1-\varepsilon)\,y + \varepsilon/K$.

> [!note] Unclear in source
> Your Notability notes end this list with "get rid of KL div." Read here as a third direction: some methods replace the KL divergence altogether. [[#6.8 Decoupled knowledge distillation (DKD)|§6.8]] keeps KL but splits it in two, which follows from the problem in [[#6.7 The accuracy gap and dark knowledge|§6.7]].

**The professor's notes on the temperature.** With $p_i = \exp(v_i/\rho)/\sum_j\exp(v_j/\rho)$ and $\rho > 0$ the sharpness controller of the softmax output:
- $\rho < 1$: dividing $v_i$ by $\rho$ **magnifies the logit gaps** across classes; $\rho > 1$ **compresses** them.
- $\rho \to 0$: $p_i \to 1$ for the target (largest-logit) class and $0$ for the others, so the softmax outputs **one-hot vectors**.
- $\rho = 1$: the softmax shows the **true relative logit magnitudes**; for a confident teacher this is peaky.
- $\rho$ very large: $v_i/\rho \to 0$, so the output is the **uniform distribution** and the teacher becomes completely uncertain.

**Label smoothing regularization, in the professor's form.** For a target class with probability $0.9$, take $\varepsilon$ from it and distribute the mass uniformly over the other $K - 1$ classes:

$$P(y = k \mid x) = \begin{cases}0.9 - \varepsilon & k = \text{target},\\ \dfrac{\varepsilon}{K - 1} & \text{otherwise}.\end{cases}$$

**Confidence penalties.** The same goal, a less peaked distribution, can be imposed through the loss by rewarding entropy. A one-hot output has entropy $H(\cdot) = 0$, a uniform one the maximum, and the professor's notes give two regularized losses that **improve entropy**:

$$L_{\text{Total}} = L_{\text{CE}} - \beta H\big(p(y \mid x)\big), \qquad L_{\text{Total}} = L_{\text{CE}} - \beta\max\{0,\ \Gamma - H(p(y \mid x))\}.$$

The first always rewards entropy; the second (with a threshold $\Gamma$) penalizes only whenever $H(\cdot) < \Gamma$ and otherwise adds no penalty. A third uses the **top-score difference**,

$$L_{\text{TSD}} = p_t - \frac{1}{K - 1}\sum_{k\ne t}p_k, \qquad L_{\text{Total}} = L_{\text{CE}} + L_{\text{TSD}},$$

the gap between the target probability $p_t$ and the average of the others, which the loss keeps small. *(Expanding on this: the entropy penalty is the "confidence penalty" of Pereyra et al. (2017). The professor's notes index the non-target classes as $k = 2, \dots, K$, i.e. with the target as class 1.)*

![[03 - Attachments/ATML_L13_confidence_penalty.svg|760]]

*(a) Entropy is 0 for a one-hot output and largest for a uniform one; the two confidence penalties push the output away from one-hot. (b) The top-score difference compares the target probability $p_t$ (orange) with the mean of the others (grey).*

All of these are **response-based** methods: they use only the teacher's output probabilities. They need very little computation, but the professor notes that their performance is not as good as one would expect, despite the logits containing high-level semantics. [[#6.7 The accuracy gap and dark knowledge|§6.7]] collects the reasons.

### 6.7 The accuracy gap and dark knowledge

Compare the accuracies. The teacher is best, the distilled student is next, and the undistilled student is lowest: distillation helps, but **there is always a gap between the teacher's accuracy and what the student attains**.

![[03 - Attachments/ATML_L13_kd_gap.svg|720]]

*(a) Teacher > distilled student > undistilled student. (b) A student that matches only the teacher's main mode ignores the smaller bump, the teacher's dark knowledge.*

Your notes give two reasons:
1. **Capacity.** The student has far fewer parameters, so the capacity it shares with the teacher is limited; some of what the teacher represents simply does not fit.
2. **The KL divergence is mode-seeking.** KL focuses on the region of the main mode and ignores the rest; what it ignores is **dark knowledge** (DK), the information in the teacher's small probabilities on the non-target classes. The teacher might not be able to teach the stripes of a tiger: the small probability it gives "tiger" for a cat image is exactly the kind of detail that gets lost.

> [!warning] Possible source inconsistency
> In [[ATML_Lecture_2 - Information Theory and Divergences#5.3 Forward KL Is Mode-Covering (Support-Seeking)|Lecture 2 §5.3]], the forward $\mathrm{KL}(p\Vert q)$ used in [[#^eq-5|eq. (5)]] is **mode-covering**; the reverse $\mathrm{KL}(q\Vert p)$ is the mode-seeking one ([[ATML_Lecture_2 - Information Theory and Divergences#5.4 Reverse KL Divergence Is Mode-Seeking|§5.4]]). The effect your notes describe is real, but it comes from a different mechanism: when the teacher is confident, the KL term is dominated by the target class and the non-target part is down-weighted. [[#6.8 Decoupled knowledge distillation (DKD)|§6.8]] makes this exact. [[ATML Lec 23 (2).pdf|Lecture 23]] states the standard property, below, and [[ATML Lec 24.pdf|Lecture 24]] states both directions ([[#7.3 Forward vs reverse KL — where the student puts its mass|§7.3]]).

**Forward KL averages over modes.** If the teacher's distribution has **two modes**, a student that cannot represent both is pushed to be **mode-covering** by the forward KL: it spreads over both modes and puts its peak on the **average**, between them, where the teacher has little mass. The dark knowledge it should pick up is the teacher's mass on every class $j \ne i$.

![[03 - Attachments/ATML_L13_forward_kl_avg.svg|700]]

*(a) Forward $\mathrm{KL}(p\Vert q)$ heavily penalizes $q \approx 0$ wherever $p > 0$, so a single-mode student must cover both teacher modes and centres itself on their average. (b) Dark knowledge: besides the target $i$, the soft label has mass on every class $j \ne i$, which encodes $\text{similarity}(x, c_j)$.*

How do we identify dark knowledge and teach it to the student? There are many techniques; the class focuses on one.

**The professor's four reasons why logit KD underperforms.**
1. **$L_{\text{DIST}}$ conflicts with $L_{\text{CE}}$:** a smaller KL divergence between $p$ and $q$ does not always lead to correct predictions by the student. In the professor's example over five classes F, C, D, W, T with true class D, the teacher gives $p = (0.13, 0.09, 0.4, 0.3, 0.08)$. A student with $q = (0.06, 0.08, 0.35, 0.4, 0.09)$ has $L_{\text{DIST}} = 0.0688$ but predicts W, which is wrong; a student with $q = (0.16, 0.04, 0.57, 0.21, 0.02)$ has the larger $L_{\text{DIST}} = 0.122$ but predicts D, which is correct ([[#Numerical Problems|Problem 34]] recomputes both). [[#6.9 Gradient conflict between the CE and KD terms|§6.9]] studies this conflict in the gradients.
2. **KL divergence is mode-matching:** it puts large emphasis on the **strong channels** (the large probabilities) at the expense of the **weak channels**, even with the temperature in the softmax. [[#6.8 Decoupled knowledge distillation (DKD)|§6.8]] makes this exact.
3. **Mixed semantics create ambiguous knowledge:** the logits $v = \text{FCL-Projection}(z)$ come from a fully connected projection of the latent $z$, in which each dimension represents a unique semantic; the projection mixes the semantics inside the logits, which creates ambiguous knowledge for the student. This is [[#6.11 Why logits lose structure — the task head|§6.11]].
4. **Teacher–student capacity gap:** a too-strong teacher can be hard for a small student to imitate, so logit KD underperforms because of the gap in capacity (the first reason above).

There are many solutions; the professor revisits only one, which is very effective and has become almost the state of the art in logit-based KD: DKD.

![[03 - Attachments/ATML_L13_kd_failures.svg|820]]

*(a) Reason 1: the student with the smaller KL to the teacher (0.0688) predicts the wrong class, and the one with the larger KL (0.122) predicts the right one. (b) Reason 2: the KL term is dominated by the strong channels, so the weak ones, the dark knowledge, barely count.*

### 6.8 Decoupled knowledge distillation (DKD)

**Decoupled Knowledge Distillation** (DKD; Zhao et al., 2022) **decouples the mode of the distribution from the rest of the distribution**. If we do not, KL focuses on matching the mode. So separate the bars: one KL for the **target class** against everything else, and one for how the **non-target classes** are distributed among themselves.

The problem is that the separated pieces **don't sum to 1**, so they are not distributions and KL cannot be applied to them directly. The fix is to **introduce hypothetical classes**:
- **TCKD** (Target-Class KD) merges all non-target classes into one hypothetical class "rest", giving a two-class distribution $b = (p_t,\ 1 - p_t)$. In your paper example the teacher gives $(0.8, 0.2)$ and the student $(0.7, 0.3)$.
- **NCKD** (Non-target-Class KD) renormalizes the non-target probabilities among themselves, $\hat p_i = p_i/(1 - p_t)$ for $i \ne t$, so they sum to 1 again.

![[03 - Attachments/ATML_L13_dkd.svg|720]]

*Teacher and student outputs (target class in orange) are split into a binary target-vs-rest distribution (TCKD) and a renormalized distribution over the non-target classes (NCKD).*

*(The decomposition, which shows why plain KD suppresses dark knowledge:)* since $p_i = (1 - p_t)\hat p_i$ for $i \ne t$ (and the same for $q$),

$$\mathrm{KL}(p\Vert q) = p_t\log\frac{p_t}{q_t} + \sum_{i\ne t}(1-p_t)\hat p_i\left[\log\frac{1-p_t}{1-q_t} + \log\frac{\hat p_i}{\hat q_i}\right],$$

and $\sum_{i\ne t}\hat p_i = 1$ collapses the middle term, giving

$$\boxed{\mathrm{KL}(p\Vert q) = \underbrace{\mathrm{KL}(b^T\Vert b^S)}_{\text{TCKD}} + (1 - p_t)\,\underbrace{\mathrm{KL}(\hat p\Vert \hat q)}_{\text{NCKD}}} \qquad\qquad\text{(6)}$$
^eq-6

The non-target part is multiplied by $1 - p_t$. A confident teacher ($p_t \to 1$) therefore switches NCKD, the dark knowledge, almost off: that is the "focus on the mode" your notes describe. DKD removes the coupling by weighting the two terms independently, $L_{\text{DKD}} = \gamma_{\text{TC}}\,\mathrm{TCKD} + \gamma_{\text{NC}}\,\mathrm{NCKD}$, with $\gamma_{\text{NC}}$ no longer tied to $p_t$. *(The weights are called $\alpha$ and $\beta$ in the DKD paper; renamed here because $\alpha$ is sparsity in [[#3.1 Masks, sparsity and density|§3.1]].)*

**The professor's derivation**, in his notation: $p_t$ is the teacher's probability for the target class, $p_{nt} = 1 - p_t = \sum_{j\ne t}p_j$, and similarly $q_t$, $q_{nt}$ for the student. Normalize the non-target probabilities as $\tilde p_j = p_j/p_{nt}$ and $\tilde q_j = q_j/q_{nt}$, so that $p_j = p_{nt}\tilde p_j$ and $q_j = q_{nt}\tilde q_j$ for all $j \ne t$. Then, with $\frac{1}{\rho^2}L_{\text{KD}} = \mathrm{KL}(p\Vert q)$,

$$\mathrm{KL}(p\Vert q) = p_t\log\frac{p_t}{q_t} + \sum_{j\ne t}p_{nt}\tilde p_j\log\frac{p_{nt}\tilde p_j}{q_{nt}\tilde q_j} = p_t\log\frac{p_t}{q_t} + p_{nt}\log\frac{p_{nt}}{q_{nt}}\underbrace{\sum_{j\ne t}\tilde p_j}_{=1} + p_{nt}\sum_{j\ne t}\tilde p_j\log\frac{\tilde p_j}{\tilde q_j},$$

so

$$\mathrm{KL}(p\Vert q) = \underbrace{\Big[p_t\log\frac{p_t}{q_t} + (1 - p_t)\log\frac{1 - p_t}{1 - q_t}\Big]}_{L_{\text{TCKD}} = \mathrm{KL}([p_t, 1 - p_t]\,\Vert\,[q_t, 1 - q_t])} + (1 - p_t)\underbrace{\sum_{j\ne t}\tilde p_j\log\frac{\tilde p_j}{\tilde q_j}}_{L_{\text{NCKD}} = \mathrm{KL}(\tilde p\Vert\tilde q)},$$

which is [[#^eq-6|eq. (6)]]. Hence $L_{\text{KD}} = \rho^2\big(L_{\text{TCKD}} + (1 - p_t)L_{\text{NCKD}}\big)$. NCKD transfers the teacher's internal dark knowledge, how it relates the non-target classes (e.g. cat vs dog similarity); but when $p_t$ increases, $L_{\text{NCKD}}$ gets less weight, which is not good. So DKD changes it to

$$\boxed{L_{\text{DKD}} = \alpha_{\text{DKD}}L_{\text{TCKD}} + \beta_{\text{DKD}}L_{\text{NCKD}}}$$

with independent weights (the professor's $\alpha$, $\beta$, renamed as above).

### 6.9 Gradient conflict between the CE and KD terms

DKD ([[#6.8 Decoupled knowledge distillation (DKD)|§6.8]]) **decouples the weights**: instead of $\alpha$ and $1 - \alpha$, the two terms get independent weights, which your notes write as $\alpha$ and $\beta$ (here $\lambda$ and $\mu$, since $\alpha$ is sparsity in [[#3.1 Masks, sparsity and density|§3.1]]):

$$L_T = \lambda L_{\text{CE}} + \mu L_{\text{KD}}, \qquad \nabla L_T = \lambda\,\nabla L_{\text{CE}} + \mu\,\nabla L_{\text{KD}}.$$

The issue is in the gradient: **the two gradients can cancel each other out.** The class measures this **conflict** by the cosine similarity of the two gradients,

$$\text{conflict} = \cos(\nabla L_{\text{CE}}, \nabla L_{\text{KD}}) = \frac{\nabla L_{\text{CE}}\cdot\nabla L_{\text{KD}}}{\lVert\nabla L_{\text{CE}}\rVert\,\lVert\nabla L_{\text{KD}}\rVert}, \qquad\qquad\text{(7)}$$
^eq-7

and in practice it is found to be **$\approx 0$ or $< 0$**: the gradients are orthogonal or point against each other.

**Why they conflict.** The one-hot label has **0 in the non-target classes; the soft labels don't.** *(The derivation below makes this concrete.)* With $\rho = 1$, the gradient of each term with respect to the student's logits is the familiar softmax gradient: $\partial L_{\text{CE}}/\partial z = q - y$ and $\partial L_{\text{KD}}/\partial z = q - p$. On a non-target class $j$, CE's gradient is $q_j > 0$, so gradient descent lowers $z_j$ towards probability 0. KD's gradient is $q_j - p_j$, which is negative whenever the teacher gives class $j$ more mass than the student, so it raises $z_j$. The two terms push the same logit in **opposite directions** on every such class. On the target class, CE always raises $z_t$ ($q_t - 1 < 0$), while KD lowers it once the student is more confident than the teacher ($q_t > p_t$). A student sitting between the one-hot label and the teacher is pulled both ways at once. (The cosine is usually measured over the parameter gradients; these are the logit gradients mapped back through the network, so the conflict carries over.)

**What it costs.** The update is $\theta_S^{(i+1)} \leftarrow \theta_S^{(i)} - \eta\,\nabla\text{loss}$. When $\nabla_{\text{KD}}$ and $\nabla_{\text{CE}}$ point apart, their sum is short (the red arrow in your notes), so each step makes little progress: **convergence becomes slow**. [[#Numerical Problems|Problem 18]] works an example with cosine $-0.97$.

### 6.10 Resolving the conflict — gradient harmonization and momentum

How to resolve the conflict? The class gave two approaches.

**① Gradient harmonization with the Gram–Schmidt procedure.** Make the cosine similarity **at least $\approx 0$**. When $g_{\text{KD}}\cdot g_{\text{CE}} < 0$, remove from $g_{\text{KD}}$ its component along $g_{\text{CE}}$, one step of Gram–Schmidt orthogonalization (your friend's sketch marks the result "ortho"):

$$g_{\text{KD}}^{\perp} = g_{\text{KD}} - \frac{g_{\text{KD}}\cdot g_{\text{CE}}}{\lVert g_{\text{CE}}\rVert^2}\,g_{\text{CE}}, \qquad g_{\text{KD}}^{\perp}\cdot g_{\text{CE}} = 0. \qquad\qquad\text{(8)}$$
^eq-8

The update then uses $\lambda g_{\text{CE}} + \mu g_{\text{KD}}^{\perp}$: the distillation signal no longer undoes the task signal, and what remains of it points in a direction the CE term does not care about. *(Expanding on this: the same projection is "gradient surgery", PCGrad (Yu et al., 2020), used for conflicting tasks in multi-task learning; when the cosine is already $\ge 0$, nothing is changed.)* [[#Numerical Problems|Problem 19]] applies it.

**② Maintain an average velocity (momentum).** Instead of following each step's gradient, keep a running average: put a **low-pass filter over a moving window** of gradients. The **exponential moving average (EMA)**

$$v_t = \beta_m\,v_{t-1} + (1 - \beta_m)\,g_t, \qquad \theta_{t+1} = \theta_t - \eta\,v_t \qquad\qquad\text{(9)}$$
^eq-9

becomes the **velocity** $v_t$, and it **provides momentum**. Here $\beta_m \in [0, 1)$ is the momentum coefficient; the window it averages over is about $1/(1 - \beta_m)$ steps. Components of the gradient that flip direction from step to step, such as the tug of war between CE and KD, average out, while the consistent direction accumulates. Your friend's note says the EMA **counters drift**: the little zig-zag arrows become one steady arrow $v_t$. *(Expanding on this: the Distillation-Oriented Trainer, DOT (Zhao et al., 2023, from the DKD authors), uses this idea with separate momenta for the CE and KD gradients, a larger one for the KD term.)* [[#Numerical Problems|Problem 20]] shows the filtering.

![[03 - Attachments/ATML_L13_grad_conflict.svg|760]]

*(a) Conflicting gradients: the angle exceeds $90^\circ$, so their sum is short and steps are slow. (b) Gram–Schmidt removes the part of $g_{\text{KD}}$ that opposes $g_{\text{CE}}$, leaving $g_{\text{KD}}^{\perp}$ orthogonal to it. (c) Momentum: the EMA of zig-zagging gradients is a steady velocity $v_t$.*

**The professor's version: gradient-matching based KD.** In almost every KD formulation there are multiple loss terms, e.g. the logit-matching loss

$$L_{\text{LM}} = \underbrace{L_{\text{CE}}}_{\text{task loss}} + \lambda\underbrace{L_{\text{KD}}}_{\text{KD loss}}, \qquad \nabla_{\theta_S}L = \underbrace{\nabla_{\theta_S}L_{\text{CE}}}_{g_{\text{CE}}} + \lambda\underbrace{\nabla_{\theta_S}L_{\text{KD}}}_{g_{\text{KD}}}.$$

$g_{\text{CE}}$ pushes the student's probabilities to match the one-hot labels, strengthening "cat vs dog"; $g_{\text{KD}}$ pushes them to match the teacher's soft labels, blending the features of cat and dog to match the teacher's uncertainty. Conflicts arise mostly for the non-target classes, which have zeros in the one-hot label but non-zero values in the teacher's soft labels, and it has been shown empirically that $\cos(g_{\text{CE}}, g_{\text{KD}}) \approx 0$ or even $< 0$ (in early epochs). The conflict **manifests as noisy, high-variance gradients**.

**How to resolve it: momentum as a temporal low-pass filter.** SGD with classic momentum keeps a **velocity** $v_t$, an exponential moving average of the gradient that accumulates the direction of persistent reduction in the loss across iterations:

$$v_{t+1} = \mu v_t - \varepsilon\nabla_\theta L_{\text{LM}}(\theta_t), \qquad \theta_{t+1} = \theta_t + v_{t+1},$$

with $\varepsilon > 0$ the learning rate and $\mu \in [0, 1]$ the momentum coefficient; the gradient is computed at the current $\theta_t$ and then $\theta_t$ is updated to $\theta_{t+1}$. (This is [[#^eq-9|eq. (9)]] without the $(1 - \beta_m)$ factor, which only rescales the learning rate.)

**Nesterov Accelerated Gradient (NAG).** Alternately, compute the gradient at the **look-ahead point** instead of at the current $\theta_t$:

$$v_{t+1} = \mu v_t - \eta\nabla_\theta L_{\text{LM}}(\theta_t + \mu v_t), \qquad \theta_{t+1} = \theta_t + v_{t+1}.$$

If $\mu v_t$ was a poor update, then $\nabla L_{\text{LM}}(\theta_t + \mu v_t)$ will point back towards $\theta_t$ more strongly than $\nabla L_{\text{LM}}(\theta_t)$ does, so NAG corrects an overshoot one step earlier.

![[03 - Attachments/ATML_L13_nag.svg|720]]

*(a) Classic momentum adds the velocity $\mu v_t$ and the gradient step taken at $\theta_t$. (b) Nesterov first moves to the look-ahead point $\theta_t + \mu v_t$ and takes the gradient there, so a poor velocity is corrected immediately.*

**How to use it in KD: DOT, the Distillation-Oriented Trainer.** Keep one momentum buffer per loss term, with its own coefficient:

$$v_{\text{CE}} \leftarrow \mu_1v_{\text{CE}} + g_{\text{CE}}, \qquad v_{\text{KD}} \leftarrow \mu_2v_{\text{KD}} + g_{\text{KD}}, \qquad \theta \leftarrow \theta - \eta(v_{\text{CE}} + v_{\text{KD}}).$$

Combined with DKD ([[#6.8 Decoupled knowledge distillation (DKD)|§6.8]]) there are three buffers:

$$v_{\text{CE}} \leftarrow \mu_1v_{\text{CE}} + g_{\text{CE}}, \quad v_{\text{TCKD}} \leftarrow \mu_2v_{\text{TCKD}} + g_{\text{TCKD}}, \quad v_{\text{NCKD}} \leftarrow \mu_3v_{\text{NCKD}} + g_{\text{NCKD}}, \quad \theta \leftarrow \theta - \eta\,(v_{\text{CE}} + v_{\text{TCKD}} + v_{\text{NCKD}}).$$

*(Expanding on why separate coefficients help: a larger $\mu$ for the KD buffer averages its gradient over a longer window, so its noisy components cancel and its consistent direction dominates, which is what lets the distillation signal win the tug of war with CE.)*

### 6.11 Why logits lose structure — the task head

Both fixes keep distilling at the **logits**. The class then asked whether the logits are the right place at all. Follow the teacher on an image $x$:

$$x \;\to\; T \;\to\; h \in \mathbb R^{d} \;\to\; \text{task head} \;\to\; v \in \mathbb R^{K} \;\to\; p \in \mathbb R^{K}$$

$h$ is the **latent of $T$**, a $d \times 1$ vector (your notes write it $z$; renamed here because $z$ is the student's logits in [[#6.1 Teacher, student and the undistilled baseline|§6.1]]). The **task head** is an MLP, so the teacher's logits are $v = \text{MLP}(h)$, a $K \times 1$ vector with $K$ the number of classes and $d \gg K$.

For the latent to be useful, we **need its dimensions to be independent of each other**: the hope is that $h_1, \dots, h_d$ hold **disentangled semantic information**, one factor per dimension (for example "has fur", "has four legs", "has wheels"). In $h$ you can then see directly *why* two classes are similar: cat and dog share the "fur" and "four legs" factors.

The task head then does two things that hide this:

1. **Mixing.** The MLP connects every latent dimension to every logit through nonlinear layers, so each logit $v_j$ is a blend of all the factors. You cannot read off which factor produced which logit.
2. **Compression.** The head maps $d$ dimensions down to $K \ll d$ numbers, so information is thrown away on the way.

The logits (and the softmax $p$ built from them) therefore still show **that** two classes are similar: cat and dog both get high probability, and this is the dark knowledge KD transfers. They no longer show **why**: the shared semantic factors are folded together and squeezed into one scalar per class. In this sense the **reasons behind the inter-class similarity structure are lost** at the logits. A student that matches only $p$ can copy the class ranking without learning the teacher's underlying factors. Recovering those factors from the logits is an **open problem**. It suggests distilling **before the head**, from the features themselves.

![[03 - Attachments/ATML_L13_task_head.svg|620]]

*The task head maps the $d$-dimensional latent $h$ to $K \ll d$ logits by mixing every dimension into every logit, so logit matching sees only the mixed result.*

### 6.12 FitNets — feature-level distillation

**FitNets** (Romero et al., 2015) distil at the **feature level**. Pass $x$ through both networks (drawn in your notes as stacks of Transformer blocks) and match an intermediate feature map of the teacher, $F_T$, with one of the student, $F_S$, by mean squared error, $\text{MSE}(F_T, F_S)$, in addition to the usual outputs $p$ and $q$.

**Problem: dimension mismatch.** $F_T$ is the **bigger tensor**, since the teacher is wider. So put a **regressor head** on the student to upsample its features, for example a **one-layer MLP**:

$$L_{\text{FitNets}} = \text{MSE}\big(F_T,\ \text{Reg}(F_S)\big). \qquad\qquad\text{(10)}$$
^eq-10

Your friend notes the regressor **can be upscaling or downscaling** (one could instead shrink $F_T$). The remaining problem: **we don't know the ideal regressor.** *(Expanding on why this matters: $\text{Reg}$ is trained together with the student. A powerful regressor can match $F_T$ on its own without the student's features learning anything; a weak one cannot even express the right mapping. The loss value does not say which happened.)* The next step is therefore to **distil semantics directly**, without asking features to match coordinate by coordinate.

**The professor's version: feature-based KD.** Instead of matching logits, match intermediate features from middle layers. The teacher's layer used is the **hint layer** and the student's the **guided layer**. FitNets uses a **regression loss on hidden-layer activations**,

$$L_{\text{HINT}} = \tfrac12\,\text{MSE}\big(W_T,\ r(W_S)\big),$$

where $W_T$ and $W_S$ are the hint and guided outputs and the **regressor** $r(\cdot)$ is a fully connected layer or convolutional layers. The full loss is

$$L_{\text{FitNets}} = L_{\text{CE}} + L_{\text{KD}} + L_{\text{HINT}}.$$

Usually FitNets is trained in **two steps**: ① train the student up to the guided layer, based on the prediction error of the hint layer, $\theta_G^* = \arg\min_{\theta_G}L_{\text{HINT}}$; ② fix $\theta_G^*$ and train the rest of the student's layers using $L_{\text{CE}}$ and $L_{\text{KD}}$. *(Expanding on this: in the original paper stage 1 initializes the lower layers and stage 2 fine-tunes the whole student; the professor's "fix" reads as using $\theta_G^*$ as the fixed starting point.)*

### 6.13 Contrastive Representation Distillation (CRD)

**CRD** (Tian, Krishnan and Isola, MIT, 2020) distils the representation with a contrastive objective. $x \sim$ class $i$ goes through both networks, giving representations $h_T$ and $h_S$ (your notes: $z_T$, $z_S$). The teacher and student representations of **the same $x$** form the **positive pair**; the teacher's pairing with images **not in class $i$** gives the **negatives** $h^-$. Over a batch of $N$ (one positive and the rest negatives),

$$L_{\text{contrastive}} = \frac{\text{sim}(h_T, h_S)}{\text{sim}(h_T, h_S) + \sum_{k=2}^{N}\text{sim}(h_T, h_k^{-})}. \qquad\qquad\text{(11)}$$
^eq-11

(Your notes write the first term of the denominator as "$\,''\,$", a ditto for the numerator.) The similarity **contains a temperature**, ignored above; in the usual form $\text{sim}(a, b) = \exp\!\big(\cos(a, b)/\tau\big)$. [[#^eq-11|Eq. (11)]] is a ratio to **maximize**, close to 1 when the student's representation is near the teacher's and far from the negatives. Training minimizes its negative log, the **InfoNCE** loss of [[ATML_Lecture_3 - Discriminative, Contrastive, and Generative Models#3.2 The Contrastive Pipeline and the InfoNCE Loss|Lecture 3 §3.2]]. The student is no longer asked to copy the teacher's coordinates, only to put the same images close together and different ones apart, which is the semantic structure. [[#Numerical Problems|Problem 22]] computes it at two temperatures.

The number of negatives is large: **on the order of 65K** in your notes. *(Expanding on this: CRD keeps the negatives in a memory bank of past embeddings rather than one batch; I recall its default as 16,384, so 65K may be a configuration mentioned in class. Treat the exact figure as unconfirmed.)*

**Ranking from class:** $\text{CRD} \gg \text{FitNets} > \text{logit matching}$.

![[03 - Attachments/ATML_L13_feature_kd.svg|820]]

*(a) FitNets: a regressor lifts the student's feature $F_S$ to the teacher's size and MSE matches it to $F_T$. (b) CRD: pull the teacher–student pair of the same $x$ together and push the teacher's embedding away from $N - 1$ negatives of other classes. (c) Adversarial distillation: a discriminator tries to tell teacher from student representations; when it is fooled ($D = 0.5$) the two match.*

The professor's notes write the CRD loss with the exponentials explicit and the batch indexed by $j$: for $x_1$ of class 1, $T(x_1) \approx S(x_1)$ is the **positive pair**, and for $x_j$ of other classes $T(x_j) \not\approx S(x_1)$ are **negatives**, with $T(\cdot)$, $S(\cdot)$ the output latents of the two models before the logits:

$$L_{\text{CRD}} = -\log\frac{\exp\big(\text{sim}(T(x_1), S(x_1))\big)}{\exp\big(\text{sim}(T(x_1), S(x_1))\big) + \sum_{j=2}^{N}\exp\big(\text{sim}(T(x_j), S(x_1))\big)}.$$

This is the negative log of [[#^eq-11|eq. (11)]] with $\text{sim}$ there standing for $\exp(\text{sim})$ here.

### 6.14 Adversarial distillation and other divergences

**Adversarial distillation** brings in a **discriminator** "Disc" that receives the teacher's and the student's representations and tries to tell them apart. The student is trained to fool it. The representations are the same when the discriminator is **fooled maximally**, outputting probability **0.5**: the GAN equilibrium of [[ATML_Lecture_4 - GANs, and Inductive Biases#1.2 The Discriminator, the Generator, and the Equilibrium|Lecture 4 §1.2]], here with the teacher's representations as the "real" data (the same device as the domain discriminator in [[ATML_Lecture_5_1 - Domain Adaptation#6.2 Adversarial-Based — Domain Discriminator and the Gradient Reversal Layer (DANN)|Lecture 5.1 §6.2]]). Your notes record that, in specific scenarios, this was shown to be **almost similar to FitNets, empirically**.

> [!note] Unclear in source
> "Proved in specific scenario that this is almost similar to FitNets, empirically" mixes a proof and an empirical finding. Read here as: in the settings studied, adversarial distillation performs about the same as FitNets.

**Other divergences.** People have tried **optimal transport**, the **Wasserstein distance** $W_D(p, q)$, instead of KL, or the **Sinkhorn** distance; your friend adds that it could be any other such distance. These are [[ATML_Lecture_2 - Information Theory and Divergences#7.3 The Optimal Transport Linear Program and the Wasserstein Distance|Lecture 2 §7.3]] and [[ATML_Lecture_2 - Information Theory and Divergences#7.5 Entropic Regularization, Sinkhorn Distance, and the Sinkhorn Algorithm|§7.5]]. *(Expanding on why one would: KL compares the two distributions class by class and ignores how classes relate; OT uses a cost between classes, so moving mass from "cat" to "tiger" can cost less than from "cat" to "truck", which builds class similarity into the loss.)*

**The professor's formulation of adversarial distillation (AKD):** use a discriminator $D$ to train the guided part $\theta_G$ of the student instead of a regression loss. $D$ is trained with a binary cross-entropy loss $L_{\text{Disc}}$ to tell whether an input feature comes from $T$ or from $S$, and the student is trained against it:

$$\min_{\theta_G}\max_D\ \mathbb E\big[\log D(W_T)\big] + \mathbb E\big[\log\big(1 - D(r(W_S))\big)\big],$$

with $W_T$, $W_S$ and $r(\cdot)$ as in FitNets ([[#6.12 FitNets — feature-level distillation|§6.12]]).

### 6.15 What knowledge gets distilled?

A **2023 paper** asks **what knowledge gets distilled**, which your friend marks as a paper to read. Its finding as noted in class: the knowledge transferred lies in a **different direction than the accuracy-maximizing direction**. The student inherits more than the teacher's accuracy. This is a **new research direction**.

The class example is **adversarial attacks**: for a cat image, the teacher looks at a particular region for its decision, and **so does the student**. *(Expanding on this: the paper is Ojha et al., "What Knowledge Gets Distilled in Knowledge Distillation?", NeurIPS 2023. It reports that students inherit teachers' localization of evidence, their vulnerability to the same adversarial perturbations, and some of their biases, even when that is not needed for accuracy.)*

The professor's notes ask which properties of the teacher transfer to the student, comparing a distilled student $S_D$ with an independently trained one $S_I$:
1. **Localization:** $T$ focuses on the cat's face; $S_D$ looks at similar regions (the face), while $S_I$ focuses on the cat's fur.
2. **Fooling:** an adversarial attack turns $x$ into $x_a$, which fools $T$; $S_D$ is also fooled, so it inherits the way $T$ is fooled.
3. **Transformation invariance:** if $T$ is invariant to a transformation $\mathcal T(\cdot)$ (colour jitter, random crop, flips, etc.), so is $S_D$: the student inherits the teacher's specific invariances.
4. **Decision boundaries:** the teacher's boundaries come from a large number of data samples; an independent student trained on limited data can fit boundaries in multiple ways, while $S_D$ mimics the teacher's boundaries, because it inherits $p_i$. (The professor adds that the boundary is tangential to the $p_i$ circles.)

![[03 - Attachments/ATML_L13_kd_knowledge.svg|820]]

*Four kinds of knowledge that transfer from $T$ to the distilled student $S_D$ but not to an independent student $S_I$: (a) where it looks, (b) which adversarial inputs fool it, (c) which transformations it ignores, (d) where its decision boundaries lie.*

---

## 7. Distillation for LLMs

Everything in [[#6. Knowledge Distillation|§6]] assumed one prediction per input. A language model makes a prediction at **every token**, conditioned on the tokens before it. That changes what can be distilled, from where, and with which loss.

### 7.1 How LLM distillation differs from classical KD

[[ATML Lec 24.pdf|Lecture 24]] opened with four differences between the KD of [[#6. Knowledge Distillation|§6]] and LLM distillation. Your notes add that **KD for a small LM is different from KD for an LLM**.

1. **Tokenizers.** The teacher $T$ and the student $S$ may use different tokenizers, so the same text $x$ is cut into different token sequences and the positions of the two models do not line up. In the sketch, $x$ goes into $T$, which outputs $p \in \mathbb R^{\lvert V\rvert \times 1}$, and into $S$, which outputs $q$, with the KD loss between them.
2. **Vocabulary size.** $\lvert V\rvert$ can differ between $T$ and $S$, so $p$ and $q$ are distributions over different sets. **How do we take a KL divergence between these two?** The KL of [[ATML_Lecture_2 - Information Theory and Divergences#5.2 Forward KL Divergence|Lecture 2 §5.2]] needs both distributions on the same set. The class answer: **take the tokenizer of $S$ as a subset of the $T$ model's**, so that every student token is also a teacher token and $p$ can be restricted to $S$'s vocabulary and renormalized. *(Expanding on this: in practice teacher and student are usually from one model family with a shared tokenizer. When tokenizers truly differ, methods align tokens across the two sequences, or compare sorted probability vectors with an optimal-transport distance as in [[#6.14 Adversarial distillation and other divergences|§6.14]], e.g. the Universal Logit Distillation loss (Boizard et al., 2024).)*
3. **Both are autoregressive.** The input comes in the form of tokens, $x_{1:T_0}$. The lecture focuses on this difference ([[#7.2 Token-level or sequence-level knowledge|§7.2]]–[[#7.7 The design loop — goal, prefixes and supervision signal|§7.7]]).
4. **Access to $T$**, in three levels:

| Access | What the student gets from $T$ | Consequence |
|---|---|---|
| **White box** | the probability vector $p \in \mathbb R^{\lvert V\rvert}$ **per token**: the complete distribution, or its logits, at every token | any divergence on full distributions, and hidden states too |
| **Grey box** | only the **top-$K$ logits** at each token | renormalize over the $K$ tokens to compute a KL divergence |
| **Black box** | only the **next token predicted by $T$**, i.e. the generated text | train on $T$'s outputs as data |

*(Precisely, for the grey box: with $\mathcal K$ the set of the teacher's top-$K$ tokens, $\tilde p_i = p_i/\sum_{j\in\mathcal K}p_j$ for $i \in \mathcal K$, and the student's $q$ is renormalized over the same $\mathcal K$ before the KL is taken; the two restricted vectors are then distributions on one set.)*

**The professor's four changes**, which overlap with the class list:
1. **The output is a sequence:** $P_T(y \mid x) = \prod_{t=1}^{T}P_T(y_t \mid x, y_{<t})$, and both $T$ and $S$ are autoregressive. Each conditions on its own next token, so $p_t, q_t \in \mathbb R^{\lvert V\rvert}$ at token position $t$ are conditioned on a prefix, and the question is **who generated this prefix, $T$ or $S$?** ([[#7.4 Which prefix does the student see?|§7.4]]).
2. **$V$ is huge**, like $\lvert V\rvert \approx 10^5$, so $P_T$ contains very rich dark knowledge even at temperature $\rho = 1$.
3. **Scale asymmetry:** $\lvert T\rvert \approx 10$–$100\times\lvert S\rvert$, and $T$ was trained on trillions of tokens, so $S$ cannot be trained from scratch to the same level. LLM distillation is therefore applied mostly to ([[#7.8 When to use LLM distillation|§7.8]]): a) retraining after pruning, b) a cheaper pre-training signal for $S$, c) post-training, to transfer reasoning, instruction following, alignment, etc.
4. **Access to $T$:** a) white box, full logits per token (e.g. Gemma 2, Llama 3.2); b) grey box, top-$K$ log-probabilities with a re-normalized KL; c) black box, $T$'s text only.

### 7.2 Token-level or sequence-level knowledge

Focusing on difference 3: the teacher sampled the tokens of a sequence, and at each position it produced a full distribution over $\lvert V\rvert$, a **family of distributions across** the positions. From the sampled tokens we also have the sequence of negative log-likelihoods $\{\mathrm{NLL}_{x_{0:T_0}}\}$, with $\mathrm{NLL}_t = -\log p(y_t \mid y_{<t})$, one number per position: the **probability of the chosen token**.

So **do we distill knowledge at the token level or the sequence level?** Distilling all $\lvert V\rvert$ values at every token is token-level distillation; distilling only one value per token, the chosen token, is sequence-level distillation:

$$\mathcal L_{\text{tok}}(\theta) = \sum_{t}\mathrm{KL}\big(p(\cdot \mid y_{<t})\,\Vert\,q_\theta(\cdot \mid y_{<t})\big), \qquad \mathcal L_{\text{seq}}(\theta) = -\sum_{t}\log q_\theta(\hat y_t \mid \hat y_{<t}), \quad \hat y \sim p . \qquad\qquad\text{(12)}$$
^eq-12

*(Expanding on this: $\mathcal L_{\text{seq}}$ is ordinary next-token cross-entropy on text the teacher wrote, sequence-level KD (Kim and Rush, 2016). It needs only black-box access; $\mathcal L_{\text{tok}}$ needs the teacher's distributions, so white- or grey-box access, and carries $\lvert V\rvert$ numbers of signal per position instead of one.)*

**The professor's framework.** The goal is to imitate $T$, and there are two mathematical views:
1. **Token-level KD:** match the next-token pdf at each prefix, $\mathrm{KL}\big(P_T(\cdot \mid x, y_{<t})\,\Vert\,q_\theta(\cdot \mid x, y_{<t})\big)$.
2. **Sequence-level KD:** match the distribution over whole responses, which by the chain rule of KL is

$$\mathrm{KL}\big(P_T(y \mid x)\,\Vert\,q_\theta(y \mid x)\big) = \sum_{t=1}^{L}\mathbb E_{y_{<t}\sim P_T}\Big[\mathrm{KL}\big(P_T(\cdot \mid x, y_{<t})\,\Vert\,q_\theta(\cdot \mid x, y_{<t})\big)\Big],$$

with $L$ the response length: the token-level KL averaged over prefixes sampled from the teacher.

| | Token-level KD (TLKD) | Sequence-level KD (SLKD) |
|---|---|---|
| Train signal | $T$'s next-token pdf | $T$'s complete response |
| Prefix | from the data | $T$'s tokens |
| Supervision | the full vocabulary $V$ | the sampled sequence |
| Loss | token $D_{\mathrm{KL}}$ | sequence NLL |

The SLKD column is $\mathcal L_{\text{seq}}$ of [[#^eq-12|eq. (12)]], the practical form that trains on $T$'s sampled sequences.

### 7.3 Forward vs reverse KL — where the student puts its mass

Digging deeper into the per-token loss: which direction of KL? In both, $i$ indexes the vocabulary.

$$\mathrm{F}_{\mathrm{KL}}(p\Vert q_\theta) = \sum_{i \in V}p_i\log\frac{p_i}{q_i}, \qquad \mathrm{R}_{\mathrm{KL}}(q_\theta\Vert p) = \sum_{i \in V}q_i\log\frac{q_i}{p_i} . \qquad\qquad\text{(13)}$$
^eq-13

- **Forward KL is support-seeking.** If $p_i \to 1$ but $q_i \to 0$, the term $p_i\log(p_i/q_i)$ blows up. So the student must not miss any probability of $T$: it spreads its mass over everything the teacher allows and, if it cannot match every mode, it averages over them (after alignment).
- **Reverse KL is mode-seeking.** If $q_i \to 1$ while $p_i \to 0$, the term $q_i\log(q_i/p_i)$ is large. So the student must not put mass where $T$ has no probability: it focuses on a high-probability region and seeks the **dominant mode**.
- **The KL direction determines where $S$ puts its mass on the next token.**

![[03 - Attachments/ATML_L13_fkl_rkl.svg|760]]

*A teacher with two modes, $p = 0.6\,\mathcal N(-2, 0.7^2) + 0.4\,\mathcal N(2.2, 0.8^2)$, fitted by a single-Gaussian student (the vocabulary is drawn as a line for the picture). (a) Forward KL gives $\mathcal N(-0.32, 2.19^2)$, the moment match: it covers both modes and peaks between them. (b) Reverse KL gives $\mathcal N(-1.98, 0.72^2)$: it sits on the dominant mode and ignores the other.*

This is the standard property of [[ATML_Lecture_2 - Information Theory and Divergences#5.3 Forward KL Is Mode-Covering (Support-Seeking)|Lecture 2 §5.3]] and [[ATML_Lecture_2 - Information Theory and Divergences#5.4 Reverse KL Divergence Is Mode-Seeking|§5.4]], and the forward-KL averaging of [[#6.7 The accuracy gap and dark knowledge|§6.7]].

**Forward KL is cross-entropy.** Your notes link $\mathcal L_{\text{CE}}$ and the forward KL. Splitting the logarithm,

$$\mathrm{F}_{\mathrm{KL}}(p\Vert q_\theta) = \sum_ip_i\log p_i - \sum_ip_i\log q_i^{(\theta)} = -H(p) + H(p, q_\theta),$$

and the teacher's entropy $H(p)$ does not depend on $\theta$. So minimizing the forward KL over $\theta$ is minimizing the cross-entropy $H(p, q_\theta)$ with the teacher's soft labels, and with a one-hot $p$ (a sampled token) it is the ordinary $\mathcal L_{\text{CE}}$.

**The professor's example.** For the next-token distributions $p_i$ (teacher) and $q_i$ (student) at the same prefix, the forward KL $\sum_ip_i\log(p_i/q_i)$ gives a large penalty when $p_i \to 1$ and $q_i \to 0$ (do not miss $T$'s possibilities), and the reverse KL $\sum_iq_i\log(q_i/p_i)$ when $p_i \to 0$ and $q_i \to 1$ (do not generate things $T$ considers bad). Over two tokens with $p = (0.5, 0.5)$ and $q = (0.99, 0.01)$:

$$\mathrm F_{\mathrm{KL}} = 0.5\ln\frac{0.5}{0.99} + 0.5\ln\frac{0.5}{0.01} \approx 1.614, \qquad \mathrm R_{\mathrm{KL}} = 0.99\ln\frac{0.99}{0.5} + 0.01\ln\frac{0.01}{0.5} \approx 0.637 .$$

The forward KL is large because $S$ almost ignores B; the reverse KL is more tolerant, because $S$ mostly chooses A, which $T$ also likes. So the forward KL makes $S$ spread its probability to cover both modes (**mass covering**), and the reverse KL makes $S$ concentrate on one high-probability mode (**mode seeking**).

The professor separates three choices that are easy to conflate: **the KL direction controls which next-token probabilities weigh the loss; the policy (on or off) controls which prefixes are visited; and token-level vs sequence-level KD says which distributions we are matching.**

### 7.4 Which prefix does the student see?

Take $(x, y) \sim$ dataset, a prompt and its response. Both teacher and student are **autoregressive** ([[ATML_Lecture_7 - LLM Foundations#1.2 Autoregressive (decoder-only) models|Lecture 7 §1.2]]), so at each position $t$ they give next-token distributions $p(\cdot \mid y_{<t})$ and $q(\cdot \mid y_{<t})$: **distributions for every token**, matched per token with a divergence as in [[#6.2 Logit matching and the combined loss|§6.2]].

What problems can occur? The key one is **what token to feed next to the student** to train it, that is, where the prefix $y_{<t}$ comes from. Three sources of information are available:
1. the **dataset**;
2. the **teacher's predictions**;
3. the **student's predictions**.

This choice **defines two areas** of LLM distillation.

The professor's notes split the prefix sources the same way: in **off-policy** distillation the ground-truth next token comes from either the dataset (**data prefixes**) or $T$ (**teacher prefixes**); in **on-policy** distillation the student generates responses and learns from the teacher's feedback on its own prefixes.

### 7.5 Off-policy distillation and exposure bias

In **off-policy distillation** the next token, and so the prefix, comes from **the teacher or the dataset**. This is teacher forcing ([[ATML_Lecture_7 - LLM Foundations#4.2 Worked example and teacher forcing|Lecture 7 §4.2]]): the student is always conditioned on good text it did not write. If you are going to use the forward KL as the loss,

$$\mathcal L_{\text{off}}(\theta) = \sum_{t}\mathrm{KL}\big(p(\cdot \mid x, y_{<t})\,\Vert\,q_\theta(\cdot \mid x, y_{<t})\big), \qquad y \text{ from } T \text{ or the dataset}, \qquad\qquad\text{(14)}$$
^eq-14

where $(x, y_{<t})$ is the **prefix**, the result of autoregression.

- Use the forward KL; the reverse KL can be used too, but there are mathematical reasons to prefer the forward one. *(Expanding on the reason: by the chain rule of KL, the forward KL between the teacher's and the student's whole-sequence distributions is $\mathrm{KL}(P_T\Vert Q_\theta) = \mathbb E_{y \sim P_T}\big[\sum_t\mathrm{KL}(p(\cdot \mid x, y_{<t})\Vert q_\theta(\cdot \mid x, y_{<t}))\big]$, an expectation over prefixes **sampled from the teacher**. So [[#^eq-14|eq. (14)]] on teacher prefixes is exactly the sequence-level forward KL. The reverse KL decomposes the same way but with prefixes from the student, which is on-policy, [[#7.6 On-policy distillation|§7.6]].)*
- We do not need to decode the student's outputs. That's why it is very fast: it saves computation, since teacher prefixes can be generated once and reused.

**Problem: exposure bias.** *(Expanding on this:)* at inference the student conditions on **its own** earlier tokens. Once it makes a mistake, it is in a prefix unlike anything it was trained on, and errors compound, because training never exposed it to its own outputs.

**The professor's off-policy + forward-KL loss:**

$$L_{\text{OF}} = \mathbb E_{(x, y)\sim\mathcal D}\Big[\sum_t\mathrm{KL}\big(p(\cdot \mid x, y_{<t})\,\Vert\,q_\theta(\cdot \mid x, y_{<t})\big)\Big],$$

with the prefixes from the dataset. It reduces to a soft-label cross-entropy: $\mathrm{KL}(p\Vert q_\theta) = \sum_ip_i\log p_i - \sum_ip_i\log q_{\theta,i}$, the first sum is a constant in $\theta$, so $\min_\theta\mathrm F_{\mathrm{KL}} = \min_\theta -\sum_ip_i\log q_{\theta,i}$. **No student decoding is needed**: the next token fed to $S$ is always from $\mathcal D$ or $T$.

The professor's example: ① take "I like red apples", $(x, y) \sim \mathcal D$; ② ask $T$ and $S$ for the next-token probabilities at each prefix; ③ compute the forward KL and update $S$; ④ repeat over the dataset. The problem is **exposure bias**: $S$ behaves poorly after generating a prefix that is rare in $\mathcal D$.

### 7.6 On-policy distillation

In **on-policy distillation** the prefix comes from the **student's own samples**: the student generates, and the teacher provides the target distribution at every token of that student-written text. The student is trained on the prefixes it will actually see at inference, which removes the exposure bias of off-policy distillation. **Use the reverse KL here.** *(Expanding on this: by the same chain rule, $\mathrm{KL}(Q_\theta\Vert P_T) = \mathbb E_{y \sim Q_\theta}\big[\sum_t\mathrm{KL}(q_\theta(\cdot \mid x, y_{<t})\Vert p(\cdot \mid x, y_{<t}))\big]$, an expectation over prefixes sampled from the student, so on-policy sampling and the reverse KL belong together; the reverse KL is also mode-seeking, which avoids the averaging of [[#6.7 The accuracy gap and dark knowledge|§6.7]]. GKD, generalized knowledge distillation (Agarwal et al., 2024), trains on student-generated sequences, and MiniLLM (Gu et al., 2024) pairs on-policy sampling with the reverse KL.)*

> [!note] Unclear in source
> Your notes label on-policy distillation "new: 2025, by Meta lab". GKD and MiniLLM above are from 2024. The 2025 work usually meant is the "On-Policy Distillation" post by Thinking Machines Lab (October 2025), so "Meta lab" may be a mishearing; check against the professor's notes.

![[03 - Attachments/ATML_L13_llm_kd.svg|760]]

*(a) Off-policy: the prefix comes from the teacher or the dataset, and the student and teacher distributions are matched on it per token; the student never sees its own mistakes (exposure bias). (b) On-policy: the student samples the next token itself, so it is trained on the prefixes it will produce at inference.*

**The professor's on-policy + reverse-KL loss:** let $S$ generate its own response,

$$L_{\text{ON}} = \mathbb E_x\,\mathbb E_{y\sim q_\theta(\cdot \mid x)}\Big[\sum_t\mathrm{KL}\big(q_\theta(\cdot \mid x, y_{<t})\,\Vert\,p(\cdot \mid x, y_{<t})\big)\Big].$$

The procedure: ① $S$ generates tokens; ② $T$ evaluates $S$'s prefixes; ③ compute the reverse KL; ④ update $S$. The student now decodes the next token and feeds it in as the next token during autoregression, exactly as it will at inference. *(The professor's notes do not attribute on-policy distillation to a particular lab, so the "Meta lab" attribution below remains unconfirmed.)*

### 7.7 The design loop — goal, prefixes and supervision signal

Your notes summarize LLM distillation as three decisions in a row.
1. **Goal: imitate the teacher model**, i.e. learn to generate tokens the same way as $T$. Decide token level or sequence level ([[#7.2 Token-level or sequence-level knowledge|§7.2]]), and whether to renormalize (grey box, [[#7.1 How LLM distillation differs from classical KD|§7.1]]) or do otherwise.
2. **Then we have prefixes.** Determine whether to do on-policy or off-policy ([[#7.5 Off-policy distillation and exposure bias|§7.5]]–[[#7.6 On-policy distillation|§7.6]]).
3. **Supervision signal from the teacher.** What signal? How should we quantify it, that is, what is the loss function? The student will minimize it, and **this completes the loop**.

The supervision signal comes in four kinds:

| Signal | What the student matches | Loss | Access |
|---|---|---|---|
| ① **text-based** | $T$'s tokens: "generate these tokens" | $\mathcal L_{\text{CE}}$ | black box |
| ② **probability-based** | $T$'s probabilities | $D_{\mathrm{KL}}$, reverse or forward ([[#^eq-13\|eq. (13)]]) | grey or white box |
| ③ **internal-representation-based** | $T$'s hidden states | MSE, as in FitNets ([[#6.12 FitNets — feature-level distillation\|§6.12]]) | fully white box |
| ④ **evaluation-based** | a score $T$ gives the student's response, e.g. 9/10 | a DPO-like loss, or RL on the student's rollouts | black box |

- **Can text-based supervision be at the sequence level or the token level? Yes, both** (your margin note): text from $T$ can be whole sequences or individual next tokens.
- ① and ② are one loss seen two ways: $\mathcal L_{\text{CE}} \Leftrightarrow \mathrm F_{\mathrm{KL}}(p\Vert q_\theta)$ up to the constant $-H(p)$ ([[#7.3 Forward vs reverse KL — where the student puts its mass|§7.3]]).
- In ④ the teacher acts as a judge: it scores the student's rollouts, and the scores train the student with a preference loss ([[ATML_Lecture_8 - LLM Alignment#7.2 The DPO pipeline and loss|Lecture 8 §7.2]]) or as an RL reward ([[ATML_Lecture_9 - RLVR, Reasoning LLMs, and Using LLMs#1.2 RLAIF: AI feedback|Lecture 9 §1.2]]).

![[03 - Attachments/ATML_L13_llm_kd_design.svg|780]]

*The design loop of LLM distillation: the goal (token- or sequence-level imitation), the prefixes (off- or on-policy) and the supervision signal, whose four kinds differ in the loss they use and the access to $T$ they need.*

The professor's notes list the concrete supervision signals from $T$ and their losses:

| Signal from $T$ | Example | Loss |
|---|---|---|
| hard tokens or responses | "generate these tokens" | CE (SFT) |
| soft probabilities or logits | "Green" 60%, "Red" 30%, "Blue" 10% | KL divergence |
| hidden states or features | "make your internal representation like mine" | MSE, cosine similarity |
| attention patterns | "pay attention to tokens similarly to me" | MSE, KLD |
| preferences or rankings | "response A is better than B" | DPO, pairwise ranking loss |
| reasoning traces | "learn these steps, then the answer" | token CE, KLD |
| reward or quality score | "your response has a score of 8/10" | MSE, policy-gradient losses |

The first two are signals ① and ②, the next two ③ (internal representations), and the last three ④-style evaluations, with reasoning traces a text-based signal on intermediate steps.

### 7.8 When to use LLM distillation

The class listed three use cases:
1. **Initialize the student**, $\theta^{(0)}$: your notes have "init S with $\theta^{(0)}$ → 1–2 iterations of teacher".
2. **Prune → fine-tune on a stronger signal**: after pruning ([[#3. Pruning|§3]]), recover accuracy by fine-tuning against the teacher's soft distributions rather than hard labels.
3. **Post-training distillation**: bring in a strong model, "Fable 5.2" in your notes, to align a model such as DeepSeek.

> [!note] Resolved by the professor's notes
> Use case 1 was only a fragment in both sets of class notes. The professor's list ([[#7.1 How LLM distillation differs from classical KD|§7.1]], change 3) reads: a) **retrain after pruning**, b) a **cheaper pre-training signal for $S$**, c) **post-training** to transfer reasoning, instruction following and alignment. Use case 1 is b): the teacher's distributions give the student a richer and cheaper pre-training signal than raw text, which matches the reading of warm-starting the student from the teacher.

Your notes end with: **generalization happens during the RL alignment stage.** *(Expanding on this: distillation, like SFT, teaches the student to imitate; the RL stage of [[ATML_Lecture_9 - RLVR, Reasoning LLMs, and Using LLMs#1.3 RLVR: a verifier in place of the learned reward model|Lecture 9 §1.3]], with rewards on its own outputs, is where the model learns behaviour beyond what it imitated.)*

![[03 - Attachments/ATML_L13_kd_map.svg|780]]

*How the distillation methods of [[#6. Knowledge Distillation|§6]]–[[#7. Distillation for LLMs|§7]] relate. From plain KD, logit-level work refines the loss (DKD) and its optimization (gradient conflict fixes). Because the task head mixes the latent, feature-level methods distil before it (FitNets, CRD, adversarial), and other divergences (OT, Sinkhorn) replace KL. LLMs add the choice of prefix (off- vs on-policy) and a set of use cases.*

---

## 8. Inference-Time Compression

[[#3. Pruning|§3]]–[[#7. Distillation for LLMs|§7]] shrink a model before it is deployed. Inference-time compression starts from the other end: we **have a trained model** $\theta^*$ and **have to make inference faster**. [[ATML Lec 24.pdf|Lecture 24]] builds a cost model for that, and [[ATML Lec 25.pdf|Lecture 25]] uses it.

### 8.1 Prefill and decode

A prompt $x_{1:T_0}$ of $T_0$ tokens goes into $\theta^*$, which produces an output $y_{1:T_1}$ of $T_1$ tokens. Text generation happens in two steps:
1. **Prefilling**, prompt processing: $\theta^*$ reads all $T_0$ tokens **simultaneously**, in one forward pass, and we wait until the **first token** is generated. That wait is the **time to first token**, TTFT.
2. **Decode**, token-by-token generation: each later token needs its own forward pass. The cost of one is the **time per output token**, TPOT.

![[03 - Attachments/ATML_L13_prefill_decode.svg|760]]

*Prefill reads the whole prompt in one pass and ends when the first output token (red) appears; decode then adds one token per pass, each conditioned on everything before it. The two phases have different costs, [[#^eq-15|eq. (15)]] and [[#^eq-16|eq. (16)]].*

This is the prefill/decode split of [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.3 Teacher forcing, prefill and decode|CS5326 Lecture 6 §2.3]]; decode reuses the KV cache of [[ATML_Lecture_7 - LLM Foundations#3.5 The KV cache|Lecture 7 §3.5]].

### 8.2 Time to first token

$$\mathrm{TTFT} \approx \max\Big(\frac{2DT_0}{\pi}, \frac{M_w}{B}\Big) \qquad\qquad\text{(15)}$$
^eq-15

| Symbol | Meaning | Unit |
|---|---|---|
| $D = \lvert\theta\rvert$ | size of the model, the number of parameters (as in [[#1.1 The model and its size\|§1.1]]) | — |
| $\pi$ | compute available (Blackwell, RTX GPUs, etc.) | FLOP/s |
| $2DT_0$ | the work of the prefill: about $2D$ FLOPs per token ([[#1.4 Compute and memory grow with size\|§1.4]]) for $T_0$ tokens | FLOPs |
| $M_w$ | total weight size in bytes: the total bytes in memory | bytes |
| $B$ | bandwidth of memory: the speed to fetch the bytes | bytes/s |

The prefill must both do $2DT_0$ FLOPs and read every weight from memory once. The two happen at the same time, so the slower one sets the time: the **max**. *(Expanding on which one wins: with 2-byte weights, $M_w = 2D$, the compute term is larger when $T_0 > \pi/B$. On an H100, $\pi \approx 10^{15}$ FLOP/s and $B = 3.35$ TB/s, so $\pi/B \approx 300$: a prompt longer than about 300 tokens makes the prefill **compute-bound**, Problem 24.)*

> [!note] Precision
> Your notes give $B$ in bits/s. For $M_w/B$ to be a time, $B$ must be in **bytes**/s, the unit of $M_w$.

The professor's notes add that **compute often limits TTFT**: for a prompt of realistic length the $2DT_0/\pi$ term is the larger one.

### 8.3 Time per output token

Each decode step does about $2D$ FLOPs for the batch's new tokens, little work, but it must read **all the weights** and **the whole KV cache** from memory, so it is limited by bandwidth:

$$\mathrm{TPOT}(t) \approx \frac{M_w + B_s\,t\,L\,m_{KV}}{B} \qquad\qquad\text{(16)}$$
^eq-16

| Symbol | Meaning |
|---|---|
| $L$ | number of layers |
| $m_{KV}$ | KV-cache bytes per token per layer (keys and values of all heads) |
| $B_s$ | batch size: users accessing the model concurrently |
| $t$ | tokens in the context at this step, prompt included |

The weights are read once per step and shared by the whole batch; each user's cache, $t\,L\,m_{KV}$ bytes, is read separately. The **total time** to answer is

$$\text{Total time} = \mathrm{TTFT} + T_1 \times \mathrm{TPOT}(T_1) . \qquad\qquad\text{(17)}$$
^eq-17

These two formulas contain everything for how we can make inference faster.

> [!warning] Possible source inconsistency
> Your notes write $\mathrm{TPOT}(t) \approx (M_w + L\times m_{KV}\times B_s)/B$, with no $t$, although TPOT is a function of $t$ and the worked example ([[#8.4 Worked example — where the bytes go|§8.4]]) multiplies the cache by the number of tokens, "$.5 \times \#$ of $T$". [[#^eq-16|Eq. (16)]] restores the factor $t$. [[ATML Lec 25.pdf|Lecture 25]] calls $m_{KV}$ the "size of KV cache / head / layer", but the example's "$L \times m_{KV} = 0.5$ MB/token across all layers" makes it per token per layer, summed over heads. *(Expanding: for multi-head attention with model width $d$ in 2-byte precision, $m_{KV} = 2 \times d \times 2$ bytes, keys and values; with $d = 4096$ and $L = 32$ that is $32 \times 16{,}384 = 524{,}288$ bytes $\approx 0.5$ MB per token, the $2 \times L \times T \times d$ of [[ATML_Lecture_7 - LLM Foundations#3.5 The KV cache|Lecture 7 §3.5]].)*

*(Tightened: TPOT grows as the context grows, so the exact decode time is $\sum_{s=1}^{T_1}\mathrm{TPOT}(T_0 + s)$. [[#^eq-17|Eq. (17)]] charges every step the cost of the last, longest one, so it is an upper bound.)*

In the professor's notes the bottleneck **shifts to memory** at decode: $B$, the memory bandwidth, is in the denominator. The professor lists $t$, the current context length, among the symbols of TPOT, which supports restoring the factor $t$ in [[#^eq-16|eq. (16)]]; $B_s = 1$ for a single user.

### 8.4 Worked example — where the bytes go

Take $M_w = 14$ GB of model weights (e.g. 7B parameters at 2 bytes each) and $L \times m_{KV} = 0.5$ MB per token across all layers. The KV cache then holds $0.5$ MB $\times$ (number of tokens). Assume a single user, $B_s = 1$:

| Scenario | Context $t$ | KV cache | Compared with $M_w = 14$ GB |
|---|---|---|---|
| ① short context | 100 tokens | 50 MB | negligible: the weights dominate |
| ② long context | 100K tokens | 50 GB | $50 \text{ GB} \gg 14 \text{ GB}$: the cache dominates |

Looking at the limiting factors of both scenarios:
- **Scenario ①.** Train an LLM and deploy it in areas where people don't have more than 100 tokens in context. There is still a problem: the **size of the model weights**, $M_w = 14$ GB, read at every step. We have to **quantize** the model ([[#4. Quantization|§4]]).
- **Scenario ②.** **The problem is the KV cache.** Start-ups are based on this (look at Y Combinator, etc.).
- This assumes $B_s = 1$. **Usually we have $B_s = 64$ to $128$ concurrent users** accessing one model, which multiplies the cache: at $t = 100$K and $B_s = 64$ it is $64 \times 50$ GB $= 3.2$ TB per step.

![[03 - Attachments/ATML_L13_kv_memory.svg|620]]

*Bytes read per decode step (log scale). At 100 tokens the cache (50 MB) is invisible next to the 14 GB of weights; at 100K tokens it is 50 GB, and with 64 users 3.2 TB, far more than the weights and far more than one GPU's memory.*

*(Expanding with a real bandwidth, $B = 3.35$ TB/s (H100): [[#^eq-16|eq. (16)]] gives $\mathrm{TPOT} \approx 14.05/3350 \approx 4.2$ ms at $t = 100$ and $64/3350 \approx 19$ ms at $t = 100$K for one user. With 64 users at 100K it would be about $0.96$ s per step, if 3.2 TB could fit at all.)*

### 8.5 Three ways to speed up decoding

How do we optimize? If we have to speed up the decode, [[#^eq-16|eq. (16)]] and [[#^eq-17|eq. (17)]] leave three options. [[ATML Lec 25.pdf|Lecture 25]] lists the quantities we can control: the model size $\lvert\theta_{\text{LLM}}\rvert$, the compute available (FLOP/s; "FPS" in your notes), the model memory $M_w$ in bytes, the memory bandwidth $B$ (an important parameter), and $m_{KV}$, the **main bottleneck**. The KV cache has to be processed in a stipulated amount of time.

1. **Fewer bytes per step**, where a step is one autoregression step: quantize the weights ([[#4. Quantization|§4]]) and shrink the KV cache ([[#9. Compressing the KV Cache|§9]]).
2. **Fewer steps** $t$: a **drafter**, a smaller model, takes the context $(x, y_{<t})$ and generates the next tokens for the LLM to check. How to train it is an open question (a start-up idea). This is **speculative decoding with a drafter**, [[#10. Speculative Decoding|§10]].
3. **Fewer layers per token**: **mixture of depths**. It was not studied in class, so read up on it on your own. *(Expanding on this: in Mixture-of-Depths (Raposo et al., 2024) a router decides, per layer, which tokens are processed and which skip the layer through the residual connection, so easy tokens use fewer layers.)*

> [!note] Unclear in source
> [[ATML Lec 24.pdf|Lecture 24]] says the drafter "generates next 100 models". Read here as generating the next tokens; how many it drafts is the $\gamma$ of [[#10. Speculative Decoding|§10]].

![[03 - Attachments/ATML_L13_inference_map.svg|780]]

*The levers of inference-time compression. The cost model of [[#8. Inference-Time Compression|§8]] gives three levers: fewer bytes per step (quantized or pruned weights, and a compressed KV cache, [[#9. Compressing the KV Cache|§9]]), fewer steps (speculative decoding, [[#10. Speculative Decoding|§10]], whose drafter is trained by the distillation of [[#6. Knowledge Distillation|§6]]–[[#7. Distillation for LLMs|§7]]), and fewer layers per token (mixture of depths, not covered).*

The professor's notes break each lever into specific methods:

![[03 - Attachments/ATML_L13_inference_speedups.svg|820]]

*The professor's map of inference-time speedups. Fewer bytes per step: fewer KV reads, a cache of fewer tokens, reading fewer tokens, fewer bits per cache entry ([[#9. Compressing the KV Cache|§9]]). Fewer sequential steps: speculative decoding with a drafter ([[#10. Speculative Decoding|§10]]), lookahead decoding, LayerSkip through self-speculation. Fewer layers per token: early exits, mixture of depths, letting easy tokens bypass layers.*

*(Expanding on the ones not covered later: **lookahead decoding** (Fu et al., 2024) guesses several future tokens with Jacobi iterations and verifies them in the same pass, with no drafter; **LayerSkip** (Elhoushi et al., 2024) trains the model so that its early layers can draft and its later layers verify, which is **self-speculation**; **early exit** stops at an intermediate layer when the prediction is already confident.)*

---

## 9. Compressing the KV Cache

At long context the KV cache is the main bottleneck ([[#8.4 Worked example — where the bytes go|§8.4]]). The structure of attention itself shows how to shrink it: most of an attention map is near zero.

### 9.1 Attention maps

At decode step $t$, the query $\vec q_t \in \mathbb R^{d_k}$ attends to the keys $\vec k_1, \dots, \vec k_t \in \mathbb R^{d_k}$, the columns of $K \in \mathbb R^{d_k \times t}$, with the **attention weights**

$$\vec\alpha_t = \mathrm{softmax}\Big(\frac{K^\top\vec q_t}{\sqrt{d_k}}\Big) \in \mathbb R^{t}, \qquad \sum_{i=1}^t\alpha_{t,i} = 1,$$

and the output of the attention head is $\vec o_t = \sum_{i=1}^t\alpha_{t,i}\vec v_i$ ([[ATML_Lecture_7 - LLM Foundations#3.1 Self-attention as a weighted sum of values|Lecture 7 §3.1]]). Stacking the rows $\vec\alpha_1, \vec\alpha_2, \dots$ gives the **attention map**, queries $t$ down and keys across. Each row sums to 1, and because of the causal mask row $t$ has only $t$ entries, so we get this thing as a pyramid, a lower triangle.

### 9.2 Four patterns, and why attention is sparse

Attention maps of trained LLMs show four recurring patterns:
1. **Attention sinks.** The first few tokens receive a large, nearly content-independent share of the mass in most heads and layers. The professor's explanation: the softmax forces the weights to sum to 1, so if the current word does not strongly need any specific past token, the attention has to go somewhere; the **sink** is where the unused attention goes, usually token 0. This is usually considered bad: a sink may not be useful. *(Expanding on why sinks form (Xiao et al., 2023): the softmax forces each row to sum to 1, so a head with nothing relevant to attend to must put its mass somewhere, and the first token, visible to every query, becomes the dump.)*
2. **Locality.** A lot of attention occurs along the diagonal: recent tokens receive a higher share, due to syntax and coherence. This is called locality of tokens or attention.
3. **Heavy hitters.** A small set of content tokens receives the remaining mass with **temporal persistence**: they keep being attended to by many later queries, forming bright columns.
4. **Long light tail.** All other tokens get very little attention.

**Therefore the attention map is always sparse:** each query only needs to attend to a few tokens, the sink, its neighbours and the heavy hitters.

![[03 - Attachments/ATML_L13_attn_patterns.svg|760]]

*The four patterns, each a causal attention map (query $t$ down, key $i \le t$ across, green = high weight): ① a sink column on the first token, ② a band along the diagonal, ③ columns under a few heavy-hitter tokens, ④ a faint remainder.*

> [!note] Resolved by the professor's notes
> Your class notes had "Pattern consists across heads not in layers". The professor's notes state it: **the pattern varies by head more than by layer**, and most heads are **sinks plus a local window**. So a uniform budget per head is wasteful for the cache, which is what the uneven budgets below fix. ("Answer lies here" beside the sink sketch is not in the professor's notes; read it as pointing at the sink as the place where the unused attention goes.)

**How do we use this fact to make inference fast?** A layer has 16 to 32 attention heads, and their patterns differ. If I know some heads are sparse, I don't need to store all of their KV cache. With $N_x$ tokens kept for head $x$ at $m_x$ bytes each, the total cache is $\sum_xm_xN_x$, spread **unevenly** across heads: sparse heads get small budgets, dense heads large ones. The professor's notes ask **how to spend a budget** and name four families: eviction ([[#9.3 Eviction|§9.3]]), selection ([[#9.4 Selection with page summaries — Quest|§9.4]]–[[#9.6 Eviction then selection, at prefill and at decode|§9.6]]), sharing ([[#9.7 Sharing — linear attention|§9.7]]) and compression ([[#9.8 Compression — shrink the input|§9.8]]).

### 9.3 Eviction

**Eviction:** decide **once** which tokens to keep and evict the rest, so both memory and bandwidth go down. Rank the tokens and put only the important ones in the KV cache. The cost is a **loss of information**: a token that is thrown out cannot be recovered, even if a later query needs it. Families:
1. **StreamingLLM**, the famous strategy: keep the **sink** tokens (about 4) plus a **locality window** of the most recent 1K–4K tokens, and evict everything else.
2. **H2O** (Heavy-Hitter Oracle): for each token, maintain the **accumulated attention score** it has received from all queries so far, and keep the tokens with the highest score:
$$A_i = \sum_{u=i}^{t}\alpha_{u,i} . \qquad\qquad\text{(18)}$$
^eq-18
With a budget of $b$ tokens, the professor's H2O keeps the $b/2$ tokens with the highest $A_i$ and the $b/2$ most recent tokens; $A_i$ is accumulated per head over the queries seen so far.
3. **Value-aware and learned eviction:** rank tokens by $A_i \times \lVert\vec v_i\rVert_2$ (the largest-norm values), or **learn the score**: how much this token is needed to reconstruct the context. *(Expanding on why: token $i$ contributes $\alpha_{t,i}\vec v_i$ to the output, a vector of length $\alpha_{t,i}\lVert\vec v_i\rVert_2$; a token with high attention but a tiny value changes the output little.)*

**Eviction is fragile:** which tokens matter changes over time, and a permanent eviction cannot recover. That motivates selection.

*(Tightened: your notes write $A_t = \sum_t\alpha_t$; the score belongs to a key $i$ and sums over the queries $u \ge i$ that attended to it, [[#^eq-18|eq. (18)]].)*

![[03 - Attachments/ATML_L13_kv_eviction.svg|760]]

*Which cached tokens survive (green). (a) StreamingLLM keeps the first tokens (sinks) and a recent window. (b) H2O keeps the tokens with the largest accumulated attention $A_i$, wherever they are, plus recent ones. Grey tokens are evicted and cannot be recovered.*

### 9.4 Selection with page summaries — Quest

The loss of information with eviction is very high. **Selection** keeps every token in memory and reads only what the current query needs. The question is about a **group of keys**: **can I know their importance without reading them**, i.e. know whether to read them without reading them? The importance of key $\vec k$ for the query is its score in $\mathrm{softmax}\big(\vec q_t^\top\vec k/\sqrt{d_k}\big)$.

A **page** is a block of consecutive KV-cache entries; the length of a page is 32–64 pairs. I want to create a **summary** of each page. **Algorithm:** find the minimum and the maximum along each key dimension $j$,

$$m_j = \min_{\vec k \in \text{page}}k_j, \qquad M_j = \max_{\vec k \in \text{page}}k_j .$$

We will always have **two vectors**, $\vec m$ and $\vec M$, regardless of how many keys are in the page, and their dimension is the dimension of a key. For a new query $\vec q_t$, **what is the largest score that any key in the page can get?** Look at the sign of each query dimension: if $q_j > 0$ choose the max, $M_j$; if $q_j < 0$ choose the min, $m_j$. This gives an **upper bound on the attention score**:

$$\vec q_t^\top\vec k \le U = \sum_{j=1}^{d_k}\max\big(q_jm_j,\ q_jM_j\big) \quad \text{for every key } \vec k \text{ in the page} . \qquad\qquad\text{(19)}$$
^eq-19

*(Why, added: $k_j \in [m_j, M_j]$ and $q_jk_j$ is linear in $k_j$, so it is largest at an endpoint; summing over $j$ bounds $\vec q_t^\top\vec k$.)*

**Worked example, page 1**, with three keys:

$$\vec k_1 = \begin{bmatrix}1\\2\\-1\end{bmatrix}, \quad \vec k_2 = \begin{bmatrix}2\\-1\\0\end{bmatrix}, \quad \vec k_3 = \begin{bmatrix}0\\1\\3\end{bmatrix} \quad\Rightarrow\quad \vec m = (0, -1, -1), \quad \vec M = (2, 2, 3) .$$

For the new query $\vec q_t = (1, -1, 2)$, $\vec q_t^\top\vec k = k^{(1)} - k^{(2)} + 2k^{(3)}$. The signs pick $M_1$, $m_2$, $M_3$, a "best key" $(2, -1, 3)$, and the bound is $U = 1\cdot2 + (-1)(-1) + 2\cdot3 = 2 + 1 + 6 = 9$. *(Check, added: the true scores are $-3$, $3$ and $5$, so the best key in the page scores 5, below the bound 9; the best key $(2, -1, 3)$ itself is not in the page.)*

> [!note] Resolved by the professor's notes
> Your class notes gave the max vector as $(2, 1, 3)$. The professor's notes have $(2, 2, 3)$, the correct per-dimension maximum used here; the bound is unaffected, because $q_2 < 0$ uses the minimum. They also record the true scores $-3$, $3$, $5$ and stress that the 9 is an upper bound, not an actual score: **no key in this page can score more than 9, known without reading the actual keys**.

**Quest** compares the bounds of all pages. With page 1 at 9, page 2 at 1, page 3 at 100 and page 4 at 3, do **top-$K$ selection**: read only the pages with the largest bounds (pages 1, 3 and 4 are ticked in your notes, $K = 3$). Nothing is removed from memory, unlike eviction; page 2 is simply not read for this query. *(Expanding on this: Quest is by Tang et al., 2024. Attention is then computed exactly over the tokens of the selected pages only, an approximation that is good when the unread pages' scores are small after the softmax.)*

The professor's own example ranks five pages with bounds 9, 3, 12, 2 and 1: pages 1 and 3 are read, pages 2, 4 and 5 are skipped, and the actual attention is computed over the loaded top-$K$ pages only. So selection cuts the bandwidth but **not** the memory: everything stays stored.

![[03 - Attachments/ATML_L13_quest.svg|760]]

*Quest on the worked example. A page of three keys is summarized by its per-dimension minimum and maximum; for $\vec q_t = (1, -1, 2)$ the bound is 9 (the true best score is 5). Across four pages with bounds 9, 1, 100 and 3, top-3 reads pages 3, 1 and 4.*

Pages are also how the cache is stored. Read about **paged attention** on your own:

![[03 - Attachments/MLSys_L08_paged.svg|760]]

*Reused from [[MLSys_Lecture_08 - Attention Kernels#5.3 PagedAttention kernels|MLSys L8 §5.3]]. A sequence's KV cache lives in fixed-size blocks scattered in GPU memory, found through a block table, the same "page" that Quest summarizes.*

These tricks enable millions of users to query: they are **engineering tricks grounded in math**.

### 9.5 Selection by clustering keys

A second way to select: plot all keys of the LLM in key space, a $d$-dimensional space ($d$ the key size). **Do clustering**, e.g. k-means (unsupervised learning), so that we have **clusters of keys**, each with a centroid. At inference I get $\vec q_t$, compare it with the centroids, and attend only to the keys of the best clusters. This is **approximate nearest neighbours** (ANN), with the dot product $\vec q_t^\top\vec k$, to be maximized, as the similarity. The professor's notes give the two steps with **cluster (centroid) indices**: at **prefill**, run k-means over the keys to get the centroids

$$\vec c_i = \frac{1}{\lvert G_i\rvert}\sum_{\vec k\in G_i}\vec k,$$

with $G_i$ the set of keys in cluster $i$; at **decode**, compute $\vec q_t^\top\vec c_i$ for every centroid, select the highest-scoring $\vec c_i$ and load only its keys.

![[03 - Attachments/ATML_L13_key_clusters.svg|720]]

*Keys clustered in key space ($\times$ = k-means centroid). The query is compared with the centroids only, and attention is computed over the keys of the best cluster (solid arrow).*

**The fundamental assumption** is a **meaningful overlap between $\vec q$ and $\vec k$**: a query's highest-scoring keys should be near it in key space. Your notes say this **never happens**, and the professor's notes give the reason: $K$ and $Q$ have different distributions, which ANN ignores. *(Expanding on this: in trained LLMs, queries and keys tend to occupy different regions of the space, so the keys nearest a query by distance need not be the ones with the largest dot product, and plain ANN indexes built on keys can miss them.)*

### 9.6 Eviction then selection, at prefill and at decode

We have eviction and then selection, and a Transformer has two stages at inference, **prefill** ($T_0$) and **decode** ($T_1$). Eviction and selection as above act during decode. For a long prompt, e.g. $10^5$ tokens, the prefill itself computes the whole $T_0 \times T_0$ attention map, so there is also **prefill selection**: computing only the parts of the map that matter. A bunch of methods are available.

**Sparse prefill.** The professor's notes focus on the prefill because its attention costs $O(T_0^2)$: identify each head's attention-pattern type during the prefill, and compute only that part of the map. Three types:
1. **A-shape:** attend to the sinks and the recent tokens;
2. **vertical-slash:** attend to globally important tokens (vertical lines) and a few diagonals;
3. **block-sparse:** attend to specific groups of tokens.

![[03 - Attachments/ATML_L13_sparse_prefill.svg|680]]

*The three prefill patterns as causal attention maps (queries down, keys across, green = computed). Only the green parts are computed, instead of the full $T_0\times T_0$ triangle.*

This settles the class sketch of a $10^5$-token prefill with "attention map computed": sparse prefill avoids computing the whole map. *(Expanding: these are the three patterns of MInference (Jiang et al., 2024), which assigns each head a pattern offline and computes only those blocks.)*

**Trained sparse attention.** Instead of finding sparsity after training, teach the model during training to work with selective attention. With the KV cache split into blocks (the professor's example: 24 tokens in 6 blocks), three branches run in parallel:
1. **compressed attention:** read one learned summary per block, giving $O_c$;
2. **selected attention:** read every token in the selected blocks, giving $O_s$;
3. **sliding-window attention:** read the local context, giving $O_w$.

They are combined with learned gates:

$$\vec o = g_c\,\vec o_c + g_s\,\vec o_s + g_w\,\vec o_w .$$

![[03 - Attachments/ATML_L13_nsa.svg|820]]

*Trained sparse attention on 24 cached tokens in 6 blocks: one summary per block (green), every token of two selected blocks (orange), and a sliding window over the most recent tokens (purple), mixed by learned gates.*

*(Expanding on this: this is the design of NSA, Native Sparse Attention (Yuan et al., DeepSeek, 2025), where the compressed branch also chooses which blocks the selected branch reads.)*

### 9.7 Sharing — linear attention

The third family, **sharing**, starts from the observation that not every head needs a full cache and not every layer needs its own. The professor lists **per-head budgets**, **sharing across layers** and **hybrid local/global layers**, and the extreme case, **linear attention**: most layers maintain a fixed-size state ($d\times d_s$) updated recurrently, so the memory is $O(1)$ in the context length. The state is the limit of KV compression, a constant-size summary of the entire past. This family keeps one shared **state** instead of a cache. **Linear attention** gets rid of the softmax. In a **state-space representation**, the state is a **summary of the entire past**, and we only store this summary:

$$S_t = S_{t-1} + \vec k_t\vec v_t^{\top}, \qquad S_0 = \text{init}, \qquad S_t \in \mathbb R^{d \times d},\ \vec k_t, \vec v_t \in \mathbb R^{d} . \qquad\qquad\text{(20)}$$
^eq-20

This is a recursive formula. With $S_0 = 0$, $S_1 = S_0 + \vec k_1\vec v_1^\top$, and by induction $S_t = \sum_{i=1}^t\vec k_i\vec v_i^\top$, a sum of outer products of the stored vectors held in one matrix. The output reads the state with the query:

$$\vec o_t^{\top} = \vec q_t^{\top}S_t = \sum_{i=1}^{t}\big(\vec q_t^{\top}\vec k_i\big)\vec v_i^{\top} . \qquad\qquad\text{(21)}$$
^eq-21

In the professor's words, information accumulates but memory does not, and the output is a weighted combination of past values without storing or reading the past keys and values. [[#^eq-21|Eq. (21)]] is attention with the softmax weights $\alpha_{t,i}$ replaced by the raw scores $\vec q_t^\top\vec k_i$, which is what lets the sum be computed once and updated. At $t = 10{,}000$ the storage goes from $10$K key and value vectors, $2 \times 10^4 \times d$ numbers, to one $d \times d$ matrix: cheaper whenever $t > d/2$.

*(Tightened: your notes write the sum as $(\vec q_t^\top\vec K_t)\vec V_i^\top$; the index of the key is $i$. Linear attention in its original form (Katharopoulos et al., 2020) also maps $\vec q, \vec k$ through a feature map and divides by a normalizer; the plain form above is the one from class.)*

![[03 - Attachments/ATML_L13_linear_attn.svg|720]]

*(a) Softmax attention stores every key and value, $2td$ numbers growing with $t$. (b) Linear attention folds each new pair into a fixed $d \times d$ state, [[#^eq-20|eq. (20)]], and reads it with the query, [[#^eq-21|eq. (21)]].*

**Gated delta attention.** The professor's notes give **Gated DeltaNet** directly from [[#^eq-20|eq. (20)]], with the first term retaining or erasing old information through the gates $\alpha_t$, $\beta_t$ and the second writing new information; it is [[#^eq-22|eq. (22)]] below. The state-of-the-art versions put learned coefficients on both terms, $S_t = (\,?\,)S_{t-1} + (\,?\,)\vec k_t\vec v_t^{\top}$, and are compared to a **Kalman filter**, inspired by feedback control systems. *(Expanding on the "?": Gated DeltaNet (Yang, Kautz and Hatamizadeh, 2025) uses*
$$S_t = \alpha_t\big(I - \beta_t\vec k_t\vec k_t^{\top}\big)S_{t-1} + \beta_t\vec k_t\vec v_t^{\top} = \alpha_tS_{t-1} + \beta_t\vec k_t\big(\vec v_t - \alpha_tS_{t-1}^{\top}\vec k_t\big)^{\top}, \qquad \alpha_t, \beta_t \in (0, 1), \qquad\qquad\text{(22)}$$
^eq-22
*with a decay gate $\alpha_t$ that forgets and a write strength $\beta_t$. The second form shows the Kalman-like step: predict $\vec v_t$ from the memory as $\alpha_tS_{t-1}^\top\vec k_t$, then correct the memory by the prediction error.)*

> [!note] Unclear in source
> Your notes open this part with "③ Sharing … Keep fact in mind" without saying which fact; it may be the sparsity of [[#9.2 Four patterns, and why attention is sparse|§9.2]]. *(Expanding: another kind of sharing is to share keys and values across heads, MQA and GQA, [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#5. MQA and GQA|CS5326 Lecture 6 §5]], which divides $m_{KV}$ by the number of heads per group.)*

### 9.8 Compression — shrink the input

The fourth family of the professor's budget question starts before the cache: **the cheapest token is one that never enters the cache.** So shrink the input itself: use fewer prompt tokens, replace long passages by summary tokens, and similar. *(Expanding on this: prompt-compression methods such as LLMLingua (Jiang et al., 2023) drop low-information tokens from the prompt, and "gist" or summary tokens (Mu et al., 2023) train the model to condense a prompt into a few learned tokens whose KV entries replace the original ones.)* Every token removed here saves its KV entry in every layer for the rest of the generation, the $m_{KV}$ term of [[#^eq-16|eq. (16)]].

---

## 10. Speculative Decoding

[[#9. Compressing the KV Cache|§9]] cut the bytes of each step. The second lever of [[#8.5 Three ways to speed up decoding|§8.5]] cuts the number of steps.

### 10.1 Why one token per pass is wasteful

Autoregression is sequential: we decode one token at a time. The model weights sit in GPU memory, and at every step the GPU has to load all of them (billions or trillions of parameters), the $M_w/B$ of [[#^eq-16|eq. (16)]]. It has all the weights loaded, but we only decode one token with them. The LLM outputs a distribution $p$ over the next token; a **drafter**, a small model, outputs a distribution $q$.

In the professor's words, we get billions of model parameters from GPU memory, but the actual computation is very small. Speculative decoding therefore aims to reduce the number of expensive sequential forward passes without changing the LLM's output probability distribution.

### 10.2 Draft and verify

**Goal:** reduce the number of expensive sequential forward passes of the model **while keeping something the same: the output distribution of the LLM**.
1. The LLM has generated a context so far (decoding stage; the prefill is already done).
2. The context is passed to the drafter, which generates $\gamma$ tokens.
3. The draft, e.g. "sat on the mat" with $\gamma = 4$, goes through a **single forward pass of the LLM** to see whether each token is accepted ($A$) or rejected ($R$). For every drafted token we see how much probability the LLM gives it: we read these $\gamma$ probabilities, from one pass.

![[03 - Attachments/MLSys_L11_draft_verify.svg|780]]

*Reused from [[MLSys_Lecture_11 - Speculative Decoding and Decode Acceleration#2.1 Draft and verify|MLSys L11 §2.1]]. The drafter proposes $\gamma = 4$ tokens; one target pass scores all positions at once; tokens are checked left to right, and the first rejection is replaced by a sample from the target and ends the round.*

The professor's example: the LLM has "The cat", the drafter proposes "sat on the mat", and the LLM (with causal masking) scores all four tokens in one pass, to accept or reject them. Inside the LLM this is the same processing as in the prefill stage ([[#8.1 Prefill and decode|§8.1]]): the GPU can reuse the model weights it loaded across multiple token positions, so verifying $\gamma$ tokens costs about as much memory traffic as generating one.

### 10.3 The acceptance rule

We have to work on **verification strategies**. Accept every drafted token $y$ with probability

$$A(y) = \min\Big(1, \frac{p(y)}{q(y)}\Big) . \qquad\qquad\text{(23)}$$
^eq-23

| Token $y$ | $p(y)$ (LLM) | $q(y)$ (drafter) | $A(y)$ |
|---|---|---|---|
| A | 0.5 | 0.7 | $0.5/0.7 = 71.4\%$ |
| B | 0.3 | 0.2 | 100% |
| C | 0.2 | 0.1 | 100% |

We do not want the drafter to be **overconfident** on any token: if its probability is greater than the LLM's, $q(y) > p(y)$, we reject the token with probability $1 - p(y)/q(y)$. So A is rejected 28.6% of the time, and B and C are always accepted. When a token is rejected, the replacement is sampled from the **residual** distribution

$$r(y) = \frac{\max\big(0, p(y) - q(y)\big)}{\sum_z\max\big(0, p(z) - q(z)\big)}, \qquad\qquad\text{(24)}$$
^eq-24

here $r = (0, 0.5, 0.5)$ over (A, B, C): a rejected A is replaced by B or C.

> [!note] Precision
> Your notes write the acceptance strategy as "Reject A, accept B or C". Precisely, A is accepted with probability $5/7$ and rejected with probability $2/7$, and after a rejection the replacement is B or C, from [[#^eq-24|eq. (24)]].

**The professor's numeric check of losslessness.** The joint probability of drafting and accepting $y$ is $P(\text{draft and accept } y) = q(y)P(\text{accept} \mid y) = q(y)A(y)$:

| $y$ | $q(y)$ | $P(\text{accept} \mid y)$ | joint |
|---|---|---|---|
| A | 0.7 | $0.5/0.7$ | 0.5 |
| B | 0.2 | 1 | 0.2 |
| C | 0.1 | 1 | 0.1 |

So $P(\text{accept}) = 0.5 + 0.2 + 0.1 = 0.8$ and $P(\text{reject}) = 0.2$. On rejection we stop at the first rejected position and resample from the residual: the **missing mass** $p - q = (-0.2, 0.1, 0.1)$, with the negative entry dropped and the rest renormalized, gives $p' = (0, 0.5, 0.5)$. The reject branch then contributes A: $0.2\times0 = 0$, B: $0.2\times0.5 = 0.1$, C: $0.2\times0.5 = 0.1$. Adding the two branches, $P(A) = 0.5 + 0 = 0.5$, $P(B) = 0.2 + 0.1 = 0.3$, $P(C) = 0.1 + 0.1 = 0.2$: exactly the target distribution $p$.

![[03 - Attachments/ATML_L13_spec_lossless.svg|680]]

*The professor's losslessness check: drafts are accepted with total probability 0.8 and rejected with 0.2; resampling the rejections from $p' = (0, 0.5, 0.5)$ fills in exactly the missing mass, so the output is distributed as $p = (0.5, 0.3, 0.2)$.*

Your [[ATML Lec 26.pdf|Lecture 26]] notes describe the same steps: on a rejection, what happens to the remaining drafted tokens, discard them or make them part of the context? Speculative decoding solves it: discard them, define the residual distribution $p - q$, where we immediately identify the problem, the negative sign, discard the negative entries, renormalize to make it a distribution, and resample from it. They add that speculative decoding is **a form of multi-token prediction without attaching multiple heads**, and that it is **mathematically lossless** but **practically not lossless** (for example when the drafter has a different vocabulary, or numerical differences between the batched verification pass and ordinary decoding).

The general argument:

**Why the output distribution is exactly $p$** *(added; [[MLSys_Lecture_11 - Speculative Decoding and Decode Acceleration#2.3 Proof that the output distribution is unchanged|MLSys L11 §2.3]] gives it in full)*: a token $y$ comes out either as an accepted draft, with probability $q(y)A(y) = \min(p(y), q(y))$, or as a replacement, with probability $P(\text{reject})\,r(y)$. Since $P(\text{reject}) = \sum_z q(z)\big(1 - A(z)\big) = \sum_z\max(0, q(z) - p(z)) = \sum_z\max(0, p(z) - q(z))$ (both equal $1 - \sum_z\min(p, q)$), the second term is $\max(0, p(y) - q(y))$, and the two add to $p(y)$. The acceptance probability of one draft is $\sum_y\min(p(y), q(y)) = 0.5 + 0.2 + 0.1 = 0.8$ here.

![[03 - Attachments/ATML_L13_spec_accept.svg|720]]

*(a) The example's target $p$, drafter $q$ and acceptance $A(y) = \min(1, p/q)$: only A, where the drafter is overconfident, can be rejected. (b) The residual used after a rejection puts all its mass where $p > q$, on B and C equally.*

### 10.4 Worked example — where the draft stops

Suppose the drafter generated, in sequence, B, C, A, C, C, C, C, B, B ($\gamma = 9$). B is accepted, C is accepted, and at A we **stop** if A is rejected: the first rejection ends the round, the drafts after it are discarded, and A's position is filled from the residual.

*(Tightened: A is rejected only with probability $2/7$. With the same $p$ and $q$ at every position, the round gives 2 accepted tokens plus 1 replacement, 3 tokens, with probability $2/7$; otherwise all 9 drafts are accepted and the target pass yields one more token from $p$ at the next position, 10 tokens, with probability $5/7$. That is $3\cdot\frac27 + 10\cdot\frac57 = 8$ tokens on average from one pass of the LLM, instead of 1.)*

### 10.5 Training the drafter

How do we train the drafter? Your notes call this a start-up idea. *(Expanding on this: the acceptance probability is $\sum_y\min(p(y), q(y)) = 1 - \mathrm{TV}(p, q)$, where $\mathrm{TV}(p, q) = \frac12\sum_y\lvert p(y) - q(y)\rvert$, since $\min(a, b) = \frac12(a + b - \lvert a - b\rvert)$. So a good drafter is one whose distribution matches the LLM's, and training it is the LLM distillation of [[#7. Distillation for LLMs|§7]], with the LLM as teacher; DistillSpec (Zhou et al., 2024) does this on-policy. [[MLSys_Lecture_11 - Speculative Decoding and Decode Acceleration#3.1 Small draft models|MLSys L11 §3.1]] covers other draft sources.)*

### 10.6 Bottlenecks, EAGLE and DUET

**The speculative-decoding bottleneck** is how to maximize the number of accepted tokens per LLM forward pass without making drafting and verification themselves expensive. The professor draws it as a triangle of three competing costs, drafter accuracy, drafter latency and verification cost, and names which one dominates in each regime:

| Regime | Bottleneck |
|---|---|
| single user, short context | drafter latency and acceptance |
| long-context reasoning | verification and KV bandwidth ([[#9. Compressing the KV Cache\|§9]]) |
| difficult generation | draft–target distribution mismatch |

![[03 - Attachments/ATML_L13_spec_bottleneck.svg|720]]

*The three costs a drafter trades off, and which one binds in each regime: a more accurate drafter is usually slower, and verifying more tokens costs more of the target's bandwidth.*

Your [[ATML Lec 26.pdf|Lecture 26]] notes add two names. The **EAGLE family** of models deals with these trade-offs. *(Expanding on this: EAGLE (Li et al., 2024) drafts at the level of the target's own top-layer features with a light head, which makes the drafter both cheap and accurate.)* **DUET** proposes something new, which your notes expect to gain traction: it tackles drafter accuracy. The LLM decodes a **reasoning trace** and then the answer; the trace gives the drafter a richer context, so even a low-quality drafter can predict the answer well.

![[03 - Attachments/ATML_L13_duet.svg|620]]

*DUET as sketched in class: the LLM writes a reasoning trace, a drafter conditioned on the trace produces the answer, and the answer is appended to the context.*

> [!note] Unclear in source
> The notes end with "if |length of trace| $\gg$ $\lvert y\rvert$ ans then people will go to SD again". Read here as: when the reasoning trace is much longer than the answer, the trace itself dominates the decoding time, so speculative decoding of the trace becomes the main lever again. The class notes give no reference for DUET; check the name and the paper before relying on it.

---

## Numerical Problems

> [!example]- Problem 1 — the sparsity budget
> A network has three layers with 1,000, 4,000 and 5,000 weights. With sparsity $\alpha = 0.9$, how many weights can be kept in total under [[#^eq-2|eq. (2)]]'s constraint?
>
> $\sum_\ell\lVert W^{(\ell)}\rVert_0 = 10{,}000$, so $\sum_\ell\lVert M^{(\ell)}\rVert_0 \le (1 - 0.9) \times 10{,}000$:
>
> $$\boxed{\text{at most } 1{,}000 \text{ weights kept}}$$

> [!example]- Problem 2 — why exact pruning is NP-hard
> How many masks keep 3 of 10 weights? How many keep 10% of 100?
>
> $$\binom{10}{3} = \frac{10\cdot9\cdot8}{3\cdot2\cdot1} = 120, \qquad \binom{100}{10} \approx \boxed{1.73\times10^{13}}$$
>
> Checking each mask would mean evaluating the loss $1.7\times10^{13}$ times for a 100-weight model, which is why the two-step approximation of [[#3.2 Pruning as constrained optimization|§3.2]] is used.

> [!example]- Problem 3 — layer-wise sparsity
> In Problem 1's network, a scheme prunes layer 1 at $\alpha_1 = 0.5$ (it is sensitive) and layers 2 and 3 at the same $\alpha'$. What must $\alpha'$ be for overall sparsity 0.9?
>
> The overall sparsity is the parameter-weighted average: $\frac{1000}{10000}(0.5) + \frac{9000}{10000}\alpha' = 0.9$, so $0.05 + 0.9\alpha' = 0.9$:
>
> $$\boxed{\alpha' = 0.944}$$
>
> The naive sum $\sum_\ell\alpha_\ell = 0.5 + 0.944 + 0.944 = 2.39$ is not 0.9, which is why the condition must be a weighted average ([[#3.3 How to group weights|§3.3]]).

> [!example]- Problem 4 — magnitude vs Wanda
> In the neuron of [[#3.5 Activation-aware pruning (Wanda)|§3.5]], $\theta_1 = 0.1$, $\theta_2 = 0.5$, and typical inputs are $\lvert x_1\rvert = 10$, $\lvert x_2\rvert = 0.5$. Which weight does each method prune, and how much output does each removal lose?
>
> Magnitude: $\lvert\theta_1\rvert = 0.1 < 0.5$, so it prunes $\theta_1$. Wanda: $\lvert\theta_1\rvert\lvert x_1\rvert = 1.0$ and $\lvert\theta_2\rvert\lvert x_2\rvert = 0.25$, so it prunes $\theta_2$. Removing $\theta_1$ loses a contribution of $1.0$; removing $\theta_2$ loses $0.25$.
>
> $$\boxed{\text{magnitude prunes } \theta_1 \text{ (loses 1.0)}; \ \text{Wanda prunes } \theta_2 \text{ (loses 0.25)}}$$

> [!example]- Problem 5 — Optimal Brain Damage
> Three weights have values $\theta = (0.4, -0.1, 0.3)$ and diagonal Hessian entries $H = (0.5, 20, 2)$. Rank them by OBD score and by magnitude.
>
> OBD scores $\frac12H_{jj}\theta_j^2$: $\frac12(0.5)(0.16) = 0.04$, $\frac12(20)(0.01) = 0.10$, $\frac12(2)(0.09) = 0.09$. Magnitudes: $0.4, 0.1, 0.3$.
>
> $$\boxed{\text{OBD prunes } \theta_1 \ (0.04); \ \text{magnitude prunes } \theta_2 \ (0.1)}$$
>
> $\theta_2$ is the smallest weight but sits in a sharply curved direction, so OBD keeps it; $\theta_1$ is the largest but the loss is flat along it.

> [!example]- Problem 6 — asymmetric uint8 quantization
> Activations range over $[-1, 3]$. Find $s$ and $z$ for uint8, quantize $x = 1.0$, and dequantize it.
>
> $q_{\min} = 0$, $q_{\max} = 255$. Then $s = (3 - (-1))/255 = 0.015686$ and $z = \text{round}(0 - (-1)/0.015686) = \text{round}(63.75) = 64$. For $x = 1.0$: $q = \text{round}(1.0/0.015686) + 64 = \text{round}(63.75) + 64 = 128$. Dequantizing: $\hat x = 0.015686 \times (128 - 64) = 1.0039$.
>
> $$\boxed{s = 0.01569, \ z = 64, \ q = 128, \ \hat x = 1.0039}$$
>
> The error, $0.0039$, is below $s/2 = 0.0078$, as it must be. Check the ends: $x = -1 \mapsto \text{round}(-63.75) + 64 = 0$ and $x = 3 \mapsto \text{round}(191.25) + 64 = 255$.

> [!example]- Problem 7 — symmetric int8 quantization
> Weights range over $[-0.6, 0.9]$. Find $s$, quantize $w = -0.5$, and find how many integer levels go unused.
>
> $s = \max(0.6, 0.9)/127 = 0.0070866$, $z = 0$. Then $q = \text{round}(-0.5/0.0070866) = \text{round}(-70.56) = -71$, and $\hat w = -71 \times 0.0070866 = -0.5031$. The most negative weight maps to $\text{round}(-0.6/0.0070866) = -85$, so the levels $-128$ to $-86$ are never used.
>
> $$\boxed{s = 0.00709, \ q = -71, \ \hat w = -0.5031, \ 43 \text{ unused levels}}$$

> [!example]- Problem 8 — the rate of a compressed LLM
> A 7B-parameter model is stored in fp16. Compare its rate with int4 quantization, and with 50% pruning plus int8.
>
> fp16: $7\times10^9 \times 16 = 1.12\times10^{11}$ bits $= 14$ GB. int4: $7\times10^9 \times 4 = 2.8\times10^{10}$ bits $= 3.5$ GB. Pruned and int8: $3.5\times10^9 \times 8 = 2.8\times10^{10}$ bits $= 3.5$ GB.
>
> $$\boxed{14 \text{ GB} \to 3.5 \text{ GB in both cases}}$$
>
> Both routes cut the rate by 4×, through different factors of [[#2.1 Rate and distortion|§2.1]]'s product (ignoring the cost of storing the mask's positions, which unstructured pruning also has to pay).

> [!example]- Problem 9 — lottery-ticket rounds
> Each round of the lottery-ticket loop prunes 20% of the remaining weights. How many rounds reach at least 97% sparsity?
>
> After $n$ rounds the density is $0.8^n$. We need $0.8^n \le 0.03$, so $n \ge \ln 0.03/\ln 0.8 = 15.7$:
>
> $$\boxed{16 \text{ rounds}}$$
>
> Each round includes a full retraining, which is the catch-22's cost ([[#3.7 The Lottery Ticket Hypothesis|§3.7]]).

> [!example]- Problem 10 — the generalization gap
> A model has training loss 0.05 and test loss 0.12. After compression the training loss is 0.07 and the test loss 0.11. Compute the gap and the distortion before and after (use test loss for $L$).
>
> Before: $\Delta = 0.12 - 0.05 = 0.07$. After: $\Delta = 0.11 - 0.07 = 0.04$. Distortion $= L(\hat\theta) - L(\theta) = 0.11 - 0.12 = -0.01$.
>
> $$\boxed{\Delta: 0.07 \to 0.04, \quad \text{distortion} = -0.01}$$
>
> A negative distortion is the left compression move of [[#1.3 Double descent|§1.3]]: the smaller model generalizes better.

> [!example]- Problem 11 — the minimum-norm solution
> Solve $\theta_1 + \theta_2 = 2$ (one sample, two parameters) with the pseudo-inverse, and compare with the solution $(2, 0)$.
>
> $A = [1\ \ 1]$, so $AA^\top = 2$ and $A^{+} = A^\top(AA^\top)^{-1} = \tfrac12[1\ \ 1]^\top$. Then $\hat\theta = A^{+}\cdot 2 = (1, 1)$, with norm $\sqrt2 = 1.414$, while $(2, 0)$ has norm 2.
>
> $$\boxed{\hat\theta = (1, 1), \ \lVert\hat\theta\rVert = 1.414 < 2}$$
>
> Both fit the data exactly; the pseudo-inverse picks the one with the smallest weights ([[#1.3 Double descent|§1.3]]).

> [!example]- Problem 12 — QAT with the straight-through estimator
> As in [[#4.7 When to quantize — QAT and the straight-through estimator|§4.7]], $H = \begin{bmatrix}1.1 & 2.2\\ -1.7 & 3.6\end{bmatrix}$ is quantized with $s = 1$, $z = 0$ and the range clipped to $[-2, 2]$. The backward pass delivers $\partial L/\partial \hat H = \begin{bmatrix}0.3 & -0.1\\ 0.2 & 0.5\end{bmatrix}$. Find $\hat H$, the true gradient through the quantizer, and $\partial L/\partial H$ under the plain STE and the clipped STE.
>
> Rounding gives $(1, 2, -2, 4)$ and clipping $4 \mapsto 2$, so $\hat H = \begin{bmatrix}1 & 2\\ -2 & 2\end{bmatrix}$. The quantizer is flat at each of these inputs, so the true gradient is $0$ everywhere. The plain STE ([[#^eq-4|eq. (4)]]) copies the incoming gradient; the clipped STE also zeroes the entry that was clipped (3.6 lies outside $[-2, 2]$):
>
> $$\boxed{\text{true: } 0; \quad \text{STE: } \begin{bmatrix}0.3 & -0.1\\ 0.2 & 0.5\end{bmatrix}; \quad \text{clipped STE: } \begin{bmatrix}0.3 & -0.1\\ 0.2 & 0\end{bmatrix}}$$

> [!example]- Problem 13 — the outlier moves $s$ and $z$
> A layer's weights lie in $[-1, 4]$. Quantize asymmetrically to uint8, then repeat after one weight becomes $10^6$ ([[#4.9 When quantization struggles — the outlier problem|§4.9]]). Where does the weight $4$ land in each case? Repeat the second case with symmetric int8.
>
> Without the outlier: $s = 5/255 = 0.01961$ and $z = \text{round}(0 + 1/0.01961) = 51$; the weight 4 gives $q = \text{round}(204) + 51 = 255$. With it: $s = (10^6 + 1)/255 = 3921.6$ and $z = \text{round}(1/3921.6) = \text{round}(0.00026) = 0$; the weight 4 gives $q = \text{round}(0.001) + 0 = 0$, so $\hat w = 0$. Symmetric int8: $s = 10^6/127 = 7874$, and every $\lvert w\rvert \le 4$ has $\lvert w\rvert/s < 0.001$, so it rounds to 0.
>
> $$\boxed{z: 51 \to 0, \quad s: 0.0196 \to 3922, \quad \text{all eleven ordinary weights} \mapsto 0}$$
>
> The outlier changes both $s$ and $z$ (the question in your paper notes), and wipes out every other weight.

> [!example]- Problem 14 — low-rank and Hadamard parameter counts
> A $4096\times4096$ weight is replaced by a rank-64 factorization. What is the compression ratio? With the parameters of a rank-16 factorization, what maximum rank does the Hadamard construction of [[#5.2 More rank from the same parameters — the Hadamard product|§5.2]] reach?
>
> Dense: $4096^2 = 16{,}777{,}216$. Rank 64: $64(4096 + 4096) = 524{,}288$, a ratio of $32$. A rank-16 factorization costs $16 \times 8192 = 131{,}072$ parameters; spent as two rank-8 branches, it has the same count and rank up to $8^2 = 64$.
>
> $$\boxed{32\times \text{ smaller}; \quad \text{rank } 64 \text{ instead of } 16 \text{ for } 131{,}072 \text{ parameters}}$$

> [!example]- Problem 15 — temperature makes a teacher lenient
> A teacher's logits are $v = (4, 2, 0)$. Compute $p$ and its entropy at $\rho = 1$ and $\rho = 4$.
>
> At $\rho = 1$: $e^4, e^2, e^0 = 54.60, 7.389, 1$, total $62.99$, so $p = (0.867, 0.117, 0.016)$ and $H = -\sum p_i\ln p_i = 0.441$ nats. At $\rho = 4$ the logits become $(1, 0.5, 0)$: $e^1, e^{0.5}, 1 = 2.718, 1.649, 1$, total $5.367$, so $p = (0.506, 0.307, 0.186)$ and $H = 1.020$ nats.
>
> $$\boxed{\rho = 1:\ (0.867, 0.117, 0.016),\ H = 0.44; \qquad \rho = 4:\ (0.506, 0.307, 0.186),\ H = 1.02}$$
>
> The maximum, for the uniform distribution, is $\ln 3 = 1.099$: at $\rho = 4$ the teacher is lenient ([[#6.5 Strict vs lenient teacher|§6.5]]) but still ranks the classes.

> [!example]- Problem 16 — distillation at high temperature is logit matching
> With $K = 3$, $\rho = 10$, teacher logits $v = (2, 0, -2)$ and student logits $z = (1, 0, -1)$ (both zero-mean), compare the exact gradient $\rho(q_i - p_i)$ with the approximation $(z_i - v_i)/K$ of [[#6.3 Why the ρ² factor — distillation becomes logit MSE|§6.3]].
>
> $p = \text{softmax}(v/10) = (0.402, 0.329, 0.269)$ and $q = \text{softmax}(z/10) = (0.367, 0.332, 0.301)$. Exact: $10(q - p) = (-0.346, 0.033, 0.313)$. Approximation: $\tfrac13(-1, 0, 1) = (-0.333, 0, 0.333)$.
>
> $$\boxed{\text{exact } (-0.346, 0.033, 0.313) \approx \text{MSE gradient } (-0.333, 0, 0.333)}$$
>
> Both push $z_1$ up and $z_3$ down towards the teacher's more spread-out logits; the approximation improves as $\rho$ grows.

> [!example]- Problem 17 — the DKD decomposition
> With four classes and target $t = 1$, the teacher gives $p = (0.8, 0.06, 0.08, 0.06)$ and the student $q = (0.7, 0.1, 0.08, 0.12)$. Compute $\mathrm{KL}(p\Vert q)$, TCKD and NCKD, and check [[#^eq-6|eq. (6)]].
>
> Directly, $\mathrm{KL} = 0.8\ln\frac{0.8}{0.7} + 0.06\ln\frac{0.06}{0.1} + 0.08\ln 1 + 0.06\ln\frac{0.06}{0.12} = 0.1068 - 0.0306 + 0 - 0.0416 = 0.0346$. TCKD on $b^T = (0.8, 0.2)$, $b^S = (0.7, 0.3)$: $0.8\ln\frac87 + 0.2\ln\frac23 = 0.1068 - 0.0811 = 0.0257$. NCKD on $\hat p = (0.3, 0.4, 0.3)$, $\hat q = (0.333, 0.267, 0.4)$: $0.3\ln0.9 + 0.4\ln1.5 + 0.3\ln0.75 = -0.0316 + 0.1622 - 0.0863 = 0.0443$.
>
> $$\boxed{0.0257 + (1 - 0.8)(0.0443) = 0.0346 = \mathrm{KL}(p\Vert q)}$$
>
> In plain KD the non-target mismatch, the larger of the two, enters with weight only $0.2$; DKD gives it its own weight $\gamma_{\text{NC}}$ ([[#6.8 Decoupled knowledge distillation (DKD)|§6.8]]).

> [!example]- Problem 18 — measuring gradient conflict
> A student gives $q = (0.6, 0.3, 0.1)$ on a three-class example with true class 1, so $y = (1, 0, 0)$; the teacher gives $p = (0.5, 0.4, 0.1)$. With $\rho = 1$, compute the logit gradients of $L_{\text{CE}}$ and $L_{\text{KD}}$, their cosine ([[#^eq-7|eq. (7)]]), and the length of the update with $\lambda = \mu = 0.5$ ([[#6.9 Gradient conflict between the CE and KD terms|§6.9]]).
>
> $g_{\text{CE}} = q - y = (-0.4, 0.3, 0.1)$ and $g_{\text{KD}} = q - p = (0.1, -0.1, 0)$. The dot product is $-0.04 - 0.03 + 0 = -0.07$, and the norms are $\sqrt{0.26} = 0.510$ and $\sqrt{0.02} = 0.141$, so $\cos = -0.07/(0.510 \times 0.141) = -0.971$. The combined gradient is $0.5g_{\text{CE}} + 0.5g_{\text{KD}} = (-0.15, 0.10, 0.05)$, of length $0.187$.
>
> $$\boxed{\cos(g_{\text{CE}}, g_{\text{KD}}) = -0.97, \quad \lVert\text{update}\rVert = 0.187 < 0.255 = \lVert 0.5\,g_{\text{CE}}\rVert}$$
>
> The student is more confident on the target than the teacher ($0.6 > 0.5$), so KD pushes the target logit down while CE pushes it up, and the KD half of the update undoes part of the CE half.

> [!example]- Problem 19 — Gram–Schmidt harmonization
> Apply [[#^eq-8|eq. (8)]] to Problem 18's gradients and give the harmonized update.
>
> $\frac{g_{\text{KD}}\cdot g_{\text{CE}}}{\lVert g_{\text{CE}}\rVert^2} = \frac{-0.07}{0.26} = -0.2692$, so $g_{\text{KD}}^{\perp} = (0.1, -0.1, 0) + 0.2692\,(-0.4, 0.3, 0.1) = (-0.0077, -0.0192, 0.0269)$. Check: $g_{\text{KD}}^{\perp}\cdot g_{\text{CE}} = 0.0031 - 0.0058 + 0.0027 = 0$. The update $0.5g_{\text{CE}} + 0.5g_{\text{KD}}^{\perp} = (-0.204, 0.140, 0.063)$.
>
> $$\boxed{g_{\text{KD}}^{\perp} = (-0.0077, -0.0192, 0.0269), \quad \text{update} = (-0.204, 0.140, 0.063)}$$
>
> The CE part of the step is now intact, and only the KD direction that CE does not oppose remains.

> [!example]- Problem 20 — momentum filters a zig-zag
> The gradient along one coordinate alternates, $g_t = 0.2 + (-1)^t$ (so $-0.8, 1.2, -0.8, \dots$), with a true average of 0.2. With $\beta_m = 0.9$ and $v_0 = 0$ in [[#^eq-9|eq. (9)]], compute $v_1$ to $v_4$ and the size of $v$'s long-run oscillation.
>
> $v_1 = 0.1(-0.8) = -0.08$; $v_2 = 0.9(-0.08) + 0.1(1.2) = 0.048$; $v_3 = 0.0432 - 0.08 = -0.0368$; $v_4 = -0.0331 + 0.12 = 0.0869$. In steady state $v_t = 0.2 + A(-1)^t$; substituting, $A(-1)^t = -0.9A(-1)^{t} + 0.1(-1)^t$, so $A = 0.1/1.9 = 0.053$.
>
> $$\boxed{v_t \to 0.2 \pm 0.053, \ \text{versus raw gradients } 0.2 \pm 1}$$
>
> The oscillation shrinks by a factor of $(1 - \beta_m)/(1 + \beta_m) = 1/19$ while the consistent component passes unchanged: the low-pass filter of [[#6.10 Resolving the conflict — gradient harmonization and momentum|§6.10]].

> [!example]- Problem 21 — the FitNets regressor
> The student's hint features are 384-dimensional per token and the teacher's 768. How many parameters does a one-layer linear regressor $\text{Reg}$ ([[#^eq-10|eq. (10)]]) need?
>
> A $384 \to 768$ linear layer has $384 \times 768$ weights and $768$ biases:
>
> $$\boxed{294{,}912 + 768 = 295{,}680 \text{ parameters}}$$
>
> These are trained with the student and thrown away afterwards; their capacity is the "ideal regressor" question of [[#6.12 FitNets — feature-level distillation|§6.12]].

> [!example]- Problem 22 — the CRD ratio and temperature
> The teacher–student positive pair has cosine 0.8, and three negatives have cosines $0.1, -0.2, 0.3$. With $\text{sim} = \exp(\cos/\tau)$, compute [[#^eq-11|eq. (11)]] and the loss $-\ln(\cdot)$ at $\tau = 0.1$ and $\tau = 1$.
>
> At $\tau = 0.1$: $e^{8} = 2981.0$ and the negatives give $e^{1} + e^{-2} + e^{3} = 2.718 + 0.135 + 20.086 = 22.94$, so the ratio is $2981.0/3003.9 = 0.9924$ and the loss $0.0077$. At $\tau = 1$: $e^{0.8} = 2.226$ against $1.105 + 0.819 + 1.350 = 3.274$, so the ratio is $2.226/5.499 = 0.405$ and the loss $0.905$.
>
> $$\boxed{\tau = 0.1:\ 0.992,\ L = 0.008; \qquad \tau = 1:\ 0.405,\ L = 0.905}$$
>
> A low temperature sharpens the differences between similarities, so the same geometry is scored as almost solved; with $\tau = 1$ the negatives still claim most of the denominator.

> [!example]- Problem 23 — the fooled discriminator
> In adversarial distillation ([[#6.14 Adversarial distillation and other divergences|§6.14]]), the discriminator outputs $D(r)$, the probability that representation $r$ came from the teacher. Its optimum is $D^*(r) = \frac{p_T(r)}{p_T(r) + p_S(r)}$. What is $D^*$ when the student's representations match the teacher's, and what is the discriminator's binary cross-entropy $-\ln D(r_T) - \ln(1 - D(r_S))$ there?
>
> If $p_S = p_T$, then $D^* = p_T/(2p_T) = 0.5$ everywhere, and the loss is $-\ln 0.5 - \ln 0.5 = 2\ln 2$:
>
> $$\boxed{D^* = 0.5, \quad \text{BCE} = 2\ln 2 = 1.386}$$
>
> This is the equilibrium of [[ATML_Lecture_4 - GANs, and Inductive Biases#1.2 The Discriminator, the Generator, and the Equilibrium|Lecture 4 §1.2]]: the discriminator can do no better than a coin flip.

> [!example]- Problem 24 — forward vs reverse KL on two tokens
> The teacher's next-token distribution over two tokens is $p = (0.5, 0.5)$ and the student's is $q = (0.9, 0.1)$. Compute the forward and the reverse KL of [[#^eq-13|eq. (13)]] (natural log). Which one penalizes the student more for nearly dropping the second token?
>
> $$\mathrm F_{\mathrm{KL}} = 0.5\ln\frac{0.5}{0.9} + 0.5\ln\frac{0.5}{0.1} = 0.5(-0.5878) + 0.5(1.6094) = 0.5108,$$
> $$\mathrm R_{\mathrm{KL}} = 0.9\ln\frac{0.9}{0.5} + 0.1\ln\frac{0.1}{0.5} = 0.9(0.5878) + 0.1(-1.6094) = 0.3681 .$$
>
> $$\boxed{\mathrm F_{\mathrm{KL}} = 0.511 > \mathrm R_{\mathrm{KL}} = 0.368}$$
>
> The forward KL weights the error by $p$, and the teacher has half its mass on the token the student almost drops, so it penalizes more: support-seeking ([[#7.3 Forward vs reverse KL — where the student puts its mass|§7.3]]). The reverse KL weights by $q$, which is small there.

> [!example]- Problem 25 — TTFT, compute or memory?
> A model has $D = 7 \times 10^9$ parameters stored in 2 bytes each ($M_w = 14$ GB) on a GPU with $\pi = 10^{15}$ FLOP/s and $B = 3.35 \times 10^{12}$ bytes/s. Find the TTFT of [[#^eq-15|eq. (15)]] for a prompt of $T_0 = 2000$ tokens, and the prompt length at which the two terms are equal.
>
> The compute term is $\frac{2DT_0}{\pi} = \frac{2 \times 7\times10^9 \times 2000}{10^{15}} = 0.028$ s, and the memory term is $\frac{M_w}{B} = \frac{14\times10^9}{3.35\times10^{12}} = 0.0042$ s. The max is the compute term. The two are equal when $T_0 = \frac{\pi M_w}{2DB} = \frac{10^{15} \times 14\times10^9}{2 \times 7\times10^9 \times 3.35\times10^{12}} \approx 299$.
>
> $$\boxed{\mathrm{TTFT} \approx 28 \text{ ms (compute-bound)}; \quad \text{crossover } T_0 \approx 299 \text{ tokens}}$$

> [!example]- Problem 26 — TPOT and total time
> Same model and GPU, $L\,m_{KV} = 0.5$ MB per token, one user. The prompt has $T_0 = 1000$ tokens and the answer $T_1 = 1000$. Find the TTFT, $\mathrm{TPOT}$ at the final context $t = 2000$ from [[#^eq-16|eq. (16)]], and the total time from [[#^eq-17|eq. (17)]].
>
> $\mathrm{TTFT} = \max(2 \times 7\times10^9 \times 1000/10^{15},\ 0.0042) = 0.014$ s. At $t = 2000$ the cache is $2000 \times 0.5$ MB $= 1$ GB, so $\mathrm{TPOT} = \frac{14 + 1}{3350}$ s $= 4.48$ ms. Then the total is $0.014 + 1000 \times 0.00448$:
>
> $$\boxed{\text{Total} \approx 4.49 \text{ s}}$$
>
> Decode dominates: 1000 passes that each read 15 GB. Because [[#^eq-17|eq. (17)]] charges every step the final TPOT, this is an upper bound ([[#8.3 Time per output token|§8.3]]).

> [!example]- Problem 27 — sizing the KV cache
> A model has $L = 32$ layers and width $d = 4096$ with multi-head attention, and stores keys and values in 2 bytes. Find $m_{KV}$, the cache per token across all layers, and the cache for $B_s = 64$ users at $t = 10^5$ tokens each. How many 80 GB GPUs would the cache alone fill?
>
> Per token per layer, keys and values take $m_{KV} = 2 \times 4096 \times 2 = 16{,}384$ bytes; across layers, $32 \times 16{,}384 = 524{,}288$ bytes $\approx 0.5$ MB. For the batch, $64 \times 10^5 \times 524{,}288 = 3.36 \times 10^{12}$ bytes:
>
> $$\boxed{L\,m_{KV} = 0.52 \text{ MB/token}; \quad 3.36 \text{ TB}, \text{ about } 42 \text{ GPUs of } 80 \text{ GB}}$$
>
> This is the 3.2 TB of [[#8.4 Worked example — where the bytes go|§8.4]] (which rounds the cache to 0.5 MB), and why the KV cache is the main bottleneck.

> [!example]- Problem 28 — a Quest bound
> A page holds the keys $\vec k_1 = (3, -1, 2)$, $\vec k_2 = (-1, 0, 1)$ and $\vec k_3 = (2, 2, -2)$. For the query $\vec q_t = (-1, 2, 1)$, compute the page summary, the bound $U$ of [[#^eq-19|eq. (19)]], and the true best score.
>
> Per dimension, $\vec m = (-1, -1, -2)$ and $\vec M = (3, 2, 2)$. The signs of $\vec q_t$ pick $m_1$ (as $q_1 < 0$), $M_2$ and $M_3$: $U = (-1)(-1) + 2\cdot2 + 1\cdot2 = 7$. The true scores are $-3 - 2 + 2 = -3$, $1 + 0 + 1 = 2$ and $-2 + 4 - 2 = 0$.
>
> $$\boxed{U = 7 \ge \max_i\vec q_t^\top\vec k_i = 2}$$

> [!example]- Problem 29 — speculative acceptance
> Over three tokens the LLM has $p = (0.6, 0.3, 0.1)$ and the drafter $q = (0.3, 0.3, 0.4)$. Find $A(y)$ for each token by [[#^eq-23|eq. (23)]], the probability that one draft is accepted, and the residual of [[#^eq-24|eq. (24)]]. Check that token 3 is output with probability $p_3$.
>
> $A = (\min(1, 2), \min(1, 1), \min(1, 0.25)) = (1, 1, 0.25)$. The acceptance probability is $\sum_y\min(p, q) = 0.3 + 0.3 + 0.1 = 0.7$. $\max(0, p - q) = (0.3, 0, 0)$, so the residual is $(1, 0, 0)$: a rejected draft is always replaced by token 1. Token 3 is output only as an accepted draft, with probability $q_3A_3 = 0.4 \times 0.25 = 0.1 = p_3$.
>
> $$\boxed{A = (1, 1, 0.25); \quad P(\text{accept}) = 0.7; \quad r = (1, 0, 0)}$$

> [!example]- Problem 30 — linear attention memory
> One head has $d = 128$. Compare the numbers stored by softmax attention (keys and values) and by linear attention ([[#^eq-20|eq. (20)]]) at $t = 10{,}000$, and find the context length above which linear attention stores less.
>
> Softmax attention stores $2td = 2 \times 10^4 \times 128 = 2{,}560{,}000$ numbers; the state stores $d^2 = 16{,}384$. Linear attention stores less when $2td > d^2$, i.e. $t > d/2 = 64$.
>
> $$\boxed{2.56\times10^6 \text{ vs } 16{,}384 \ (\approx 156\times \text{ less}); \quad t > 64}$$

> [!example]- Problem 31 — the professor's asymmetric example
> Quantize $x \in [2, 10]$ to uint8, $q \in [0, 255]$, with [[#4.3 Asymmetric quantization|§4.3]]. Find $s$ and $z$, quantize $x = 6$, and check that the endpoints map to 0 and 255.
>
> $s = (10 - 2)/(255 - 0) = 0.031373$ and $z = \text{round}(0 - 2/0.031373) = \text{round}(-63.75) = -64$. For $x = 6$: $\text{round}(6/0.031373) = \text{round}(191.25) = 191$, so $q = 191 - 64 = 127$, and $\hat x = s(q - z) = 0.031373 \times 191 = 5.992$. For $x = 2$: $\text{round}(63.75) - 64 = 0$; for $x = 10$: $\text{round}(318.75) - 64 = 319 - 64 = 255$.
>
> $$\boxed{s = 0.0314,\quad z = -64,\quad q(6) = 127,\quad \hat x = 5.992}$$
>
> The error $0.008$ is below $s/2 = 0.0157$, as [[#4.2 Scale, zero-point and levels|§4.2]] promises.

> [!example]- Problem 32 — the zero-point compensation terms
> $X = s_x(Q_x - z_x)$ with $Q_x = [3\ \ 1]$, $s_x = 0.5$, $z_x = 1$, and $W = s_w(Q_w - z_w)$ with $Q_w = [4\ \ 6]^\top$, $s_w = 0.25$, $z_w = 2$ ($K = 2$). Compute $Y = XW$ directly and by [[#^eq-3a|eq. (3a)]].
>
> Directly: $X = 0.5\,[2\ \ 0] = [1\ \ 0]$ and $W = 0.25\,[2\ \ 4]^\top = [0.5\ \ 1]^\top$, so $Y = 1(0.5) + 0(1) = 0.5$. By [[#^eq-3a|eq. (3a)]]: $Q_xQ_w = 12 + 6 = 18$, $z_wQ_x\mathbf 1 = 2(3 + 1) = 8$, $z_x\mathbf 1Q_w = 1(4 + 6) = 10$, $Kz_xz_w = 2(1)(2) = 4$, so $Y = 0.5 \times 0.25\,(18 - 8 - 10 + 4) = 0.125 \times 4$.
>
> $$\boxed{Y = 0.5 \text{ both ways}}$$
>
> Only $18$ needs an integer GEMM; $10$ and $4$ are fixed after training and fuse into the bias.

> [!example]- Problem 33 — LoRA vs LoHa at equal cost
> A layer has $m = n = 1024$. Compare LoRA with $r = 16$ and LoHa with $\bar r = r/2 = 8$ ([[#5.3 LoRA, LoHa and other variants|§5.3]]): trainable parameters and maximum rank.
>
> LoRA: $r(m + n) = 16 \times 2048 = 32{,}768$ parameters, rank $\le 16$. LoHa: $2\bar r(m + n) = 2 \times 8 \times 2048 = 32{,}768$ parameters, rank $\le \bar r^2 = 64$.
>
> $$\boxed{32{,}768 \text{ parameters each; rank } 16 \text{ vs up to } 64}$$

> [!example]- Problem 34 — a smaller KL, a wrong prediction
> The teacher gives $p = (0.13, 0.09, 0.4, 0.3, 0.08)$ over F, C, D, W, T with true class D. Compute $\mathrm{KL}(p\Vert q)$ (natural log) for $q_1 = (0.06, 0.08, 0.35, 0.4, 0.09)$ and $q_2 = (0.16, 0.04, 0.57, 0.21, 0.02)$, and say which student predicts correctly.
>
> For $q_1$: $0.13\ln\frac{0.13}{0.06} + 0.09\ln\frac{0.09}{0.08} + 0.4\ln\frac{0.4}{0.35} + 0.3\ln\frac{0.3}{0.4} + 0.08\ln\frac{0.08}{0.09} = 0.1005 + 0.0106 + 0.0534 - 0.0863 - 0.0094 = 0.0688$. For $q_2$: $-0.0270 + 0.0730 - 0.1417 + 0.1070 + 0.1109 = 0.1222$. Student 1's largest probability is on W, student 2's on D.
>
> $$\boxed{\mathrm{KL}_1 = 0.0688 \text{ (predicts W, wrong)},\quad \mathrm{KL}_2 = 0.122 \text{ (predicts D, correct)}}$$
>
> This is reason 1 of [[#6.7 The accuracy gap and dark knowledge|§6.7]]. (The professor's $q_1$ sums to 0.98; the KL is computed on the values as given.)

> [!example]- Problem 35 — what quantization does to decode time
> A 7B-parameter model decodes for one user at short context, so TPOT $\approx M_w/B$ ([[#^eq-16|eq. (16)]]) with $B = 3.35$ TB/s. Compare FP16, INT8 and INT4 weights.
>
> $M_w = D\,b/8$ ([[#1.4 Compute and memory grow with size|§1.4]]): FP16 $= 14$ GB, INT8 $= 7$ GB, INT4 $= 3.5$ GB. TPOT $= 14/3350 = 4.18$ ms, $7/3350 = 2.09$ ms, $3.5/3350 = 1.04$ ms.
>
> $$\boxed{4.2 \text{ ms},\ 2.1 \text{ ms},\ 1.0 \text{ ms per token}}$$
>
> At short context the weights are the whole cost, so halving the bits halves the time per token: the bandwidth argument for quantization in [[#8.4 Worked example — where the bytes go|§8.4]].

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Generalization gap | $\Delta = \mathbb E_{P(x,y)}[\ell] - \frac1N\sum_i\ell(f_\theta(x_i), y_i)$ | [[#1.2 The generalization gap\|§1.2]], [[ATML_Lecture_1 - Representation and Generalization Theory#5.1 The IID Setting and the Generalization Bound\|L1 §5.1]] |
| Minimum-norm solution | $\hat x = A^{+}y$, $A^{+} = A^\top(AA^\top)^{-1}$ | [[#1.3 Double descent\|§1.3]] |
| Weight memory | $D\,b/8$ bytes; 7B: 28 / 14 / 7 GB in FP32 / FP16 / INT8; Adam state $3D$ floats; training $\approx 6D$ FLOPs/token | [[#1.4 Compute and memory grow with size\|§1.4]] |
| Rate | $(\#\text{ non-zero params})\times(\text{bits per param})$ | [[#2.1 Rate and distortion\|§2.1]] |
| Distortion | $L(\hat\theta) - L(\theta)$, ideally $\le 0$ | [[#2.1 Rate and distortion\|§2.1]] |
| Layer proxy | $\lVert\hat Wx - Wx\rVert_F$ | [[#2.2 A layer-level proxy for distortion\|§2.2]] |
| Rate–distortion objective ([[#^eq-1\|eq. (1)]]) | $\min_{\hat W}\text{Rate} + \beta\,\text{Distortion}$ | [[#2.3 The rate–distortion objective\|§2.3]] |
| Information bottleneck ([[#^eq-1a\|eq. (1a)]]) | $Z^* = \arg\min_{p(z\mid x)} I(X;Z) - \beta I(Y;Z)$, $\beta > 0$ | [[#2.5 The information bottleneck\|§2.5]], [[ATML_Lecture_2 - Information Theory and Divergences#3.5 Mutual Information\|L2 §3.5]] |
| Low-rank approximation | $W \approx BA$, $r(d_o + d_i)$ params | [[#2.4 Four families of compression\|§2.4]], [[ATML_Lecture_10 - Fine-Tuning#8.1 The low-rank update\|L10 §8.1]] |
| Pruning mask | $\hat W = W\odot M$, $M\in\{0,1\}$ | [[#3.1 Masks, sparsity and density\|§3.1]] |
| Sparsity and density | $\alpha = \#\text{removed}/D$, $1 - \alpha = \#\text{retained}/D$ | [[#3.1 Masks, sparsity and density\|§3.1]] |
| Pruning problem ([[#^eq-2\|eq. (2)]]) | $\min\mathbb E[L(f_{\hat W}(x), y)]$ s.t. $\sum_\ell\lVert M^{(\ell)}\rVert_0 \le (1-\alpha)\sum_\ell\lVert W^{(\ell)}\rVert_0$ | [[#3.2 Pruning as constrained optimization\|§3.2]] |
| Search size | $\binom{D}{(1-\alpha)D}$ | [[#3.2 Pruning as constrained optimization\|§3.2]] |
| Layer-wise sparsity | $\sum_\ell\frac{D_\ell}{D}\alpha_\ell = \alpha$ | [[#3.3 How to group weights\|§3.3]] |
| Taylor estimate | $\Delta L \approx -\frac{\partial L}{\partial\theta_j}\theta_j + \frac12H_{jj}\theta_j^2$ | [[#3.4 How to score groups\|§3.4]] |
| Zero-order score | $\lvert\theta_{ij}\rvert$; group $\lVert\theta_j\rVert_2^2$ | [[#3.4 How to score groups\|§3.4]] |
| First-order (SNIP) | $\lvert(\partial L/\partial\theta_{ij})\,\theta_{ij}\rvert$; grad-norm $\lVert\partial L/\partial\theta_j\rVert_2$ | [[#3.4 How to score groups\|§3.4]] |
| Second-order (OBD) | $\frac12H_{jj}\theta_j^2$ | [[#3.4 How to score groups\|§3.4]] |
| OBS update | $\delta\theta = -\frac{\theta_q}{[H^{-1}]_{qq}}H^{-1}e_q$, cost $\frac{\theta_q^2}{2[H^{-1}]_{qq}}$ | [[#3.4 How to score groups\|§3.4]] |
| Wanda | $\lvert\theta_{ij}\rvert\cdot\lVert X_j\rVert_2$ | [[#3.5 Activation-aware pruning (Wanda)\|§3.5]] |
| Lottery ticket | $(\theta_0, M)$; rewind survivors to $\theta_0$ | [[#3.7 The Lottery Ticket Hypothesis\|§3.7]] |
| Affine map | $CA/BA = C'A'/B'A'$ | [[#4.1 Mapping reals to integers\|§4.1]] |
| Integer ranges | signed $[-2^{b-1}, 2^{b-1}-1]$; unsigned $[0, 2^b - 1]$ | [[#4.2 Scale, zero-point and levels\|§4.2]] |
| Quantize ([[#^eq-3\|eq. (3)]]) | $q = \operatorname{clip}(\text{round}(x/s) + z, q_{\min}, q_{\max})$ | [[#4.2 Scale, zero-point and levels\|§4.2]] |
| Dequantize | $\hat x = s(q - z)$, error $\le s/2$ | [[#4.2 Scale, zero-point and levels\|§4.2]] |
| Asymmetric | $s = \frac{x_{\max} - x_{\min}}{q_{\max} - q_{\min}}$, $z = \text{round}(q_{\min} - x_{\min}/s)$ | [[#4.3 Asymmetric quantization\|§4.3]] |
| Symmetric | $z = 0$, $s = \max(\lvert x_{\min}\rvert, \lvert x_{\max}\rvert)/q_{\max}$ | [[#4.4 Symmetric quantization\|§4.4]] |
| Integer matmul | $Wx \approx s_ws_x(Q_wq_x)$ | [[#4.5 What quantization touches, and integer arithmetic\|§4.5]] |
| Full integer matmul ([[#^eq-3a\|eq. (3a)]]) | $Y \approx s_xs_w[Q_xQ_w - z_wQ_x\mathbf 1 - z_x\mathbf 1Q_w + Kz_xz_w\mathbf 1]$; requantize $Q_Y \approx \frac{s_\theta s_x}{s_y}(Q_\theta\otimes Q_x) + \beta$ | [[#4.5 What quantization touches, and integer arithmetic\|§4.5]] |
| Rate as cost | $\text{Rate} \approx \#\text{params}\times\#\text{bits/param}$, minimized at a given distortion | [[#4.6 Quantize and dequantize along the network\|§4.6]], [[#2.1 Rate and distortion\|§2.1]] |
| Straight-through estimator ([[#^eq-4\|eq. (4)]]) | $\partial\hat H/\partial H := 1$, so $\partial L/\partial H = \partial L/\partial\hat H$ | [[#4.7 When to quantize — QAT and the straight-through estimator\|§4.7]] |
| Outlier scale | $s \approx x_{\max}/(2^b - 1)$ set by one value; $z = \text{round}(q_{\min} - x_{\min}/s) \to q_{\min}$ | [[#4.9 When quantization struggles — the outlier problem\|§4.9]] |
| Low-rank compression | $\hat W = BA$, $mn \to r(m+n)$ params, rank $\le r$ | [[#5.1 Replacing W by two thin matrices\|§5.1]], [[ATML_Lecture_10 - Fine-Tuning#8.1 The low-rank update\|L10 §8.1]] |
| Hadamard rank bound | $\text{rank}(X\odot Y) \le \text{rank}(X)\,\text{rank}(Y)$; $(B_1A_1)\odot(B_2A_2)$ reaches $r^2$ with $2r(m+n)$ params | [[#5.2 More rank from the same parameters — the Hadamard product\|§5.2]] |
| LoRA ([[#^eq-4a\|eq. (4a)]]) and LoHa | $O = \Theta x + b + \alpha_{\text{LoRA}}BAx$; LoHa $(B_1A_1)\odot(B_2A_2)$, $\bar r = r/2$: same $(m+n)r$ params, rank $\le r^2/4$ | [[#5.3 LoRA, LoHa and other variants\|§5.3]], [[ATML_Lecture_10 - Fine-Tuning#8.1 The low-rank update\|L10 §8.1]] |
| Temperature softmax | $p_i = e^{v_i/\rho}/\sum_j e^{v_j/\rho}$, $q_i = e^{z_i/\rho}/\sum_j e^{z_j/\rho}$ | [[#6.1 Teacher, student and the undistilled baseline\|§6.1]], [[#6.6 Shaping the teacher's distribution — temperature and label smoothing\|§6.6]] |
| Distillation loss ([[#^eq-5\|eq. (5)]]) | $L_T = \lambda L_{\text{CE}} + (1-\lambda)\rho^2\,\mathrm{KL}(p\Vert q)$ | [[#6.2 Logit matching and the combined loss\|§6.2]], [[ATML_Lecture_10 - Fine-Tuning#3.5 Distillation-based fine-tuning\|L10 §3.5]] |
| High-temperature gradient | $\partial L_{\text{DIST}}/\partial z_i = \rho(q_i - p_i) \approx (z_i - v_i)/K$, i.e. logit MSE | [[#6.3 Why the ρ² factor — distillation becomes logit MSE\|§6.3]] |
| Label smoothing | $y_{\text{LS}} = (1-\varepsilon)y + \varepsilon/K$ | [[#6.6 Shaping the teacher's distribution — temperature and label smoothing\|§6.6]] |
| Confidence penalties | $L_{\text{CE}} - \beta H(p)$; $L_{\text{CE}} - \beta\max\{0, \Gamma - H(p)\}$; $L_{\text{TSD}} = p_t - \frac{1}{K-1}\sum_{k\ne t}p_k$ | [[#6.6 Shaping the teacher's distribution — temperature and label smoothing\|§6.6]] |
| DKD decomposition ([[#^eq-6\|eq. (6)]]) | $\mathrm{KL}(p\Vert q) = \mathrm{KL}(b^T\Vert b^S) + (1-p_t)\,\mathrm{KL}(\hat p\Vert\hat q)$, $\hat p_i = p_i/(1-p_t)$ | [[#6.8 Decoupled knowledge distillation (DKD)\|§6.8]] |
| DKD loss | $\gamma_{\text{TC}}\,\mathrm{TCKD} + \gamma_{\text{NC}}\,\mathrm{NCKD}$ | [[#6.8 Decoupled knowledge distillation (DKD)\|§6.8]] |
| DKD, professor's form | $L_{\text{KD}} = \rho^2(L_{\text{TCKD}} + (1 - p_t)L_{\text{NCKD}}) \to \alpha_{\text{DKD}}L_{\text{TCKD}} + \beta_{\text{DKD}}L_{\text{NCKD}}$ | [[#6.8 Decoupled knowledge distillation (DKD)\|§6.8]] |
| Decoupled weights | $L_T = \lambda L_{\text{CE}} + \mu L_{\text{KD}}$, $\nabla L_T = \lambda\nabla L_{\text{CE}} + \mu\nabla L_{\text{KD}}$ | [[#6.9 Gradient conflict between the CE and KD terms\|§6.9]] |
| Logit gradients ($\rho = 1$) | $\partial L_{\text{CE}}/\partial z = q - y$, $\partial L_{\text{KD}}/\partial z = q - p$ | [[#6.9 Gradient conflict between the CE and KD terms\|§6.9]] |
| Gradient conflict ([[#^eq-7\|eq. (7)]]) | $\cos(\nabla L_{\text{CE}}, \nabla L_{\text{KD}})$, observed $\approx 0$ or $< 0$ | [[#6.9 Gradient conflict between the CE and KD terms\|§6.9]] |
| Gram–Schmidt harmonization ([[#^eq-8\|eq. (8)]]) | $g_{\text{KD}}^{\perp} = g_{\text{KD}} - \frac{g_{\text{KD}}\cdot g_{\text{CE}}}{\lVert g_{\text{CE}}\rVert^2}g_{\text{CE}}$ | [[#6.10 Resolving the conflict — gradient harmonization and momentum\|§6.10]] |
| EMA momentum ([[#^eq-9\|eq. (9)]]) | $v_t = \beta_m v_{t-1} + (1-\beta_m)g_t$, $\theta_{t+1} = \theta_t - \eta v_t$ | [[#6.10 Resolving the conflict — gradient harmonization and momentum\|§6.10]] |
| Classic momentum and NAG | $v_{t+1} = \mu v_t - \varepsilon\nabla L(\theta_t)$ vs $v_{t+1} = \mu v_t - \eta\nabla L(\theta_t + \mu v_t)$; $\theta_{t+1} = \theta_t + v_{t+1}$ | [[#6.10 Resolving the conflict — gradient harmonization and momentum\|§6.10]] |
| Task head | $v = \text{MLP}(h)$, $h \in \mathbb R^d \to v \in \mathbb R^K$, $d \gg K$ | [[#6.11 Why logits lose structure — the task head\|§6.11]] |
| DOT | $v_{\text{CE}} \leftarrow \mu_1v_{\text{CE}} + g_{\text{CE}}$, $v_{\text{KD}} \leftarrow \mu_2v_{\text{KD}} + g_{\text{KD}}$, $\theta \leftarrow \theta - \eta(v_{\text{CE}} + v_{\text{KD}})$ | [[#6.10 Resolving the conflict — gradient harmonization and momentum\|§6.10]] |
| FitNets ([[#^eq-10\|eq. (10)]]) | $\text{MSE}(F_T, \text{Reg}(F_S))$ | [[#6.12 FitNets — feature-level distillation\|§6.12]] |
| CRD ([[#^eq-11\|eq. (11)]]) | $\frac{\text{sim}(h_T,h_S)}{\text{sim}(h_T,h_S) + \sum_{k=2}^N\text{sim}(h_T,h_k^-)}$, $\text{sim} = e^{\cos/\tau}$ | [[#6.13 Contrastive Representation Distillation (CRD)\|§6.13]], [[ATML_Lecture_3 - Discriminative, Contrastive, and Generative Models#3.2 The Contrastive Pipeline and the InfoNCE Loss\|L3 §3.2]] |
| FitNets, professor's form | $L_{\text{HINT}} = \frac12\text{MSE}(W_T, r(W_S))$; $L_{\text{FitNets}} = L_{\text{CE}} + L_{\text{KD}} + L_{\text{HINT}}$, two-stage | [[#6.12 FitNets — feature-level distillation\|§6.12]] |
| Optimal discriminator | $D^* = p_T/(p_T + p_S) = 0.5$ when matched | [[#6.14 Adversarial distillation and other divergences\|§6.14]], [[ATML_Lecture_4 - GANs, and Inductive Biases#1.2 The Discriminator, the Generator, and the Equilibrium\|L4 §1.2]] |
| Adversarial KD | $\min_{\theta_G}\max_D\mathbb E[\log D(W_T)] + \mathbb E[\log(1 - D(r(W_S)))]$ | [[#6.14 Adversarial distillation and other divergences\|§6.14]] |
| Token- vs sequence-level KD ([[#^eq-12\|eq. (12)]]) | $\sum_t\mathrm{KL}(p(\cdot\mid y_{<t})\Vert q_\theta(\cdot\mid y_{<t}))$ vs $-\sum_t\log q_\theta(\hat y_t\mid\hat y_{<t})$, $\hat y\sim p$ | [[#7.2 Token-level or sequence-level knowledge\|§7.2]] |
| Sequence-level KL (chain rule) | $\mathrm{KL}(P_T(y\mid x)\Vert q_\theta(y\mid x)) = \sum_t\mathbb E_{y_{<t}\sim P_T}[\mathrm{KL}(P_T(\cdot\mid x,y_{<t})\Vert q_\theta(\cdot\mid x,y_{<t}))]$ | [[#7.2 Token-level or sequence-level knowledge\|§7.2]] |
| Forward and reverse KL ([[#^eq-13\|eq. (13)]]) | $\sum_ip_i\log\frac{p_i}{q_i}$ (support-seeking), $\sum_iq_i\log\frac{q_i}{p_i}$ (mode-seeking) | [[#7.3 Forward vs reverse KL — where the student puts its mass\|§7.3]], [[ATML_Lecture_2 - Information Theory and Divergences#5.4 Reverse KL Divergence Is Mode-Seeking\|L2 §5.4]] |
| Forward KL as CE | $\mathrm F_{\mathrm{KL}}(p\Vert q_\theta) = -H(p) + H(p, q_\theta)$ | [[#7.3 Forward vs reverse KL — where the student puts its mass\|§7.3]], [[#7.7 The design loop — goal, prefixes and supervision signal\|§7.7]] |
| Grey-box renormalization | $\tilde p_i = p_i/\sum_{j\in\mathcal K}p_j$, $i \in \mathcal K$ (top-$K$) | [[#7.1 How LLM distillation differs from classical KD\|§7.1]] |
| Off-policy loss ([[#^eq-14\|eq. (14)]]) | $\sum_t\mathrm{KL}(p(\cdot\mid x,y_{<t})\Vert q_\theta(\cdot\mid x,y_{<t}))$, $y$ from $T$ or data | [[#7.5 Off-policy distillation and exposure bias\|§7.5]], [[#7.6 On-policy distillation\|§7.6]] |
| On-policy loss | $L_{\text{ON}} = \mathbb E_x\mathbb E_{y\sim q_\theta}[\sum_t\mathrm{KL}(q_\theta(\cdot\mid x,y_{<t})\Vert p(\cdot\mid x,y_{<t}))]$ | [[#7.6 On-policy distillation\|§7.6]] |
| TTFT ([[#^eq-15\|eq. (15)]]) | $\max\big(\frac{2DT_0}{\pi}, \frac{M_w}{B}\big)$ | [[#8.2 Time to first token\|§8.2]] |
| TPOT ([[#^eq-16\|eq. (16)]]) | $\frac{M_w + B_s\,t\,L\,m_{KV}}{B}$ | [[#8.3 Time per output token\|§8.3]], [[#10.1 Why one token per pass is wasteful\|§10.1]] |
| Total time ([[#^eq-17\|eq. (17)]]) | $\mathrm{TTFT} + T_1\,\mathrm{TPOT}(T_1)$ (upper bound) | [[#8.3 Time per output token\|§8.3]] |
| KV cache per token | $L\,m_{KV}$, $m_{KV} = 2\times d\times\text{bytes}$; e.g. $32\times16$ KiB $= 0.5$ MB | [[#8.4 Worked example — where the bytes go\|§8.4]], [[ATML_Lecture_7 - LLM Foundations#3.5 The KV cache\|L7 §3.5]] |
| Attention weights | $\vec\alpha_t = \mathrm{softmax}(K^\top\vec q_t/\sqrt{d_k})$, rows sum to 1 | [[#9.1 Attention maps\|§9.1]] |
| H2O score ([[#^eq-18\|eq. (18)]]) | $A_i = \sum_{u\ge i}\alpha_{u,i}$; variant $A_i\lVert\vec v_i\rVert_2$ | [[#9.3 Eviction\|§9.3]] |
| Quest bound ([[#^eq-19\|eq. (19)]]) | $\vec q^\top\vec k \le \sum_j\max(q_jm_j, q_jM_j)$ | [[#9.4 Selection with page summaries — Quest\|§9.4]] |
| Key centroids | prefill $\vec c_i = \frac{1}{\lvert G_i\rvert}\sum_{\vec k\in G_i}\vec k$; decode reads the cluster with the largest $\vec q_t^\top\vec c_i$ | [[#9.5 Selection by clustering keys\|§9.5]] |
| Linear attention ([[#^eq-20\|eq. (20)]], [[#^eq-21\|eq. (21)]]) | $S_t = S_{t-1} + \vec k_t\vec v_t^\top$, $\vec o_t^\top = \vec q_t^\top S_t = \sum_i(\vec q_t^\top\vec k_i)\vec v_i^\top$ | [[#9.7 Sharing — linear attention\|§9.7]] |
| Gated delta rule ([[#^eq-22\|eq. (22)]]) | $S_t = \alpha_t(I - \beta_t\vec k_t\vec k_t^\top)S_{t-1} + \beta_t\vec k_t\vec v_t^\top$ | [[#9.7 Sharing — linear attention\|§9.7]] |
| Trained sparse attention | $\vec o = g_c\vec o_c + g_s\vec o_s + g_w\vec o_w$ (compressed, selected, window) | [[#9.6 Eviction then selection, at prefill and at decode\|§9.6]] |
| Acceptance ([[#^eq-23\|eq. (23)]]) | $A(y) = \min(1, p(y)/q(y))$; $P(\text{accept}) = \sum_y\min(p,q) = 1 - \mathrm{TV}(p,q)$ | [[#10.3 The acceptance rule\|§10.3]], [[#10.5 Training the drafter\|§10.5]], [[MLSys_Lecture_11 - Speculative Decoding and Decode Acceleration#2.2 The acceptance rule\|MLSys L11 §2.2]] |
| Residual ([[#^eq-24\|eq. (24)]]) | $r(y) = \max(0, p - q)/\sum_z\max(0, p - q)$ | [[#10.3 The acceptance rule\|§10.3]] |
| Losslessness | $q(y)A(y) + P(\text{reject})\,r(y) = \min(p,q) + \max(0, p - q) = p(y)$; e.g. $0.5 + 0 = 0.5$, $0.2 + 0.1 = 0.3$, $0.1 + 0.1 = 0.2$ | [[#10.3 The acceptance rule\|§10.3]] |

---

## Summary

- **Why compress ([[#1. Why Compress a Model|§1]])**
  - Here $D$ is the parameter count and $N$ the number of samples, the reverse of Lecture 7.
  - The generalization gap is actual risk minus empirical risk.
  - Double descent: test loss falls, peaks at the interpolation point $D \approx N$, and falls again for $D \gg N$, where SGD picks the minimum-norm solution $A^{+}y$.
  - A model before the peak can be compressed to lower test loss; a model in the interpolation region can lose many parameters for little loss.
  - FLOPs and memory (weights, activations, optimizer states) grow with $D$.
  - Training costs about $6D$ FLOPs per token; weights take $Db/8$ bytes (7B: 28/14/7 GB in FP32/FP16/INT8), Adam's state $3D$ floats, plus activations and the KV cache.

- **Rate–distortion ([[#2. Compression as Rate–Distortion|§2]])**
  - Rate = non-zero parameters × bits per parameter; distortion = $L(\hat\theta) - L(\theta)$, ideally zero or negative.
  - Distortion is approximated per layer by $\lVert\hat Wx - Wx\rVert_F$.
  - Compression minimizes rate + $\beta$·distortion, an information-bottleneck trade-off.
  - Pruning cuts non-zero parameters, quantization cuts bits per parameter; low-rank ($W \approx BA$) and distillation shrink the parameter count.
  - Information bottleneck: $\min I(X;Z) - \beta I(Y;Z)$ forgets input detail while keeping what predicts $Y$; training moves through fitting, compression and (the professor's label) overfitting phases.

- **Pruning ([[#3. Pruning|§3]])**
  - $\hat W = W\odot M$ with a binary mask; sparsity $\alpha$ is the fraction removed, density $1 - \alpha$ the fraction kept.
  - Exact pruning searches $\binom{D}{(1-\alpha)D}$ masks and is NP-hard, so group weights and discard the lowest-scoring groups.
  - Unstructured groups are single weights (simple, high sparsity, little speed-up); structured groups are filters, channels or layers (real speed-up, coarser); layer-wise schemes split $\alpha$ per layer as a weighted average.
  - Scores: magnitude (zero-order), SNIP $\lvert g\theta\rvert$ (first-order), OBD $\frac12H_{jj}\theta^2$ (second-order, diagonal Hessian); OBS also adjusts the other weights.
  - Wanda scores $\lvert\theta\rvert\cdot\lVert X\rVert$, because a small weight on a large input can matter more than a large weight on a small input.
  - Prune before (PBT), during (PDT) or after training (PAT, the most common).
  - Lottery tickets: a sparse sub-network, rewound to its initial weights, trains to the dense accuracy; finding it still needs the dense training.
  - The professor's notes confirm $\alpha = 1 - \lVert\hat\theta\rVert_0/\lVert\theta\rVert_0$ (fraction removed) and a binary mask; magnitude scoring fails when input scales differ, which Wanda fixes.

- **Quantization ([[#4. Quantization|§4]])**
  - An affine map from reals to $2^b$ integer levels: $q = \text{round}(x/s) + z$, recovered as $s(q - z)$.
  - Asymmetric (activations): $s = (x_{\max} - x_{\min})/(q_{\max} - q_{\min})$, $z = \text{round}(q_{\min} - x_{\min}/s)$.
  - Symmetric (weights): $z = 0$, $s = \max\lvert x\rvert/q_{\max}$; simpler arithmetic, but lopsided ranges waste levels.
  - Pruning touches only weights; quantization also touches activations, which makes integer-only matrix multiplication possible.
  - Quantize (A) through the layers, dequantize (B) before the LM head so the softmax sees real logits; bit-widths can differ per head.
  - QAT trains with quantization in the forward pass; rounding has zero gradient, so the STE treats it as the identity in the backward pass.
  - PTQ quantizes a trained model; activation-aware methods (AWQ) protect weights whose inputs are large, like Wanda in pruning.
  - One outlier sets $s$ (and, for asymmetric, $z$), so every ordinary value collapses into a few levels; fixes include clipping, higher-precision outliers and finer granularity.
  - Quantizer $q = \operatorname{clip}(\lfloor x/s\rceil + z)$; $(s, z)$ per tensor (outlier-sensitive), per channel or per group (64 columns, LLMs); integer GEMM plus zero-point compensation terms fused into the bias, then requantize; quantization cuts the cost per operation, pruning the number of operations.
  - Mixed precision (which bits for which layer) is an open problem; quantization usually beats pruning in practice; NAS searches bits and pruning jointly, e.g. for edge devices.

- **Low-rank approximation ([[#5. Low-Rank Approximation|§5]])**
  - Drop $W$ and keep $BA$: $mn \to r(m+n)$ parameters; $r$ is the capacity, more $r$ means more memory and less distortion.
  - $\text{rank}(X\odot Y) \le \text{rank}X\cdot\text{rank}Y$, so $(B_1A_1)\odot(B_2A_2)$ reaches rank $r^2$ for the parameters of a rank-$2r$ product.
  - LoRA freezes $\Theta$ and trains $BA$ ($O = \Theta x + b + \alpha BAx$); LoHa with $\bar r = r/2$ has LoRA's parameter count but rank up to $r^2/4$; LoKr and Khatri–Rao variants also exist.

- **Knowledge distillation ([[#6. Knowledge Distillation|§6]])**
  - A frozen large teacher, a small trained student that is deployed; the baseline is the undistilled student trained on $L_{\text{CE}}$ only.
  - $L_T = \lambda L_{\text{CE}} + (1-\lambda)\rho^2\mathrm{KL}(p\Vert q)$; the notes' minus sign belongs only to the cross-entropy form.
  - $\rho^2$ keeps the gradient size independent of temperature; at high $\rho$ the gradient is $\approx (z_i - v_i)/K$, so distillation becomes logit MSE.
  - Soft labels carry similarity between classes that one-hot labels lack; a one-hot teacher adds no information.
  - A lenient teacher (higher entropy) is better than a strict one, but a uniform teacher is useless; shape it with temperature or label smoothing.
  - Teacher > student > undistilled student; the gap comes from limited capacity and lost dark knowledge on non-target classes.
  - DKD splits KL into TCKD (target vs a hypothetical "rest" class) and NCKD (renormalized non-target classes); plain KD weights NCKD by $1 - p_t$, so a confident teacher hides it, and DKD weights the two separately.
  - Hard labels say only $x \in$ class $i$; soft labels add $\text{similarity}(x, c_j)$. Forward KL makes a one-mode student cover a two-mode teacher, peaking at their average.
  - With independent weights, $\nabla L_{\text{CE}}$ and $\nabla L_{\text{KD}}$ conflict (cosine $\approx 0$ or $< 0$): one-hot targets push non-target logits to 0, soft labels pull them up, so updates are short and convergence slow.
  - Fixes: Gram–Schmidt removes the opposing component of $g_{\text{KD}}$ (cosine $\to 0$); momentum (EMA, a low-pass filter) keeps the average direction.
  - The task head $v = \text{MLP}(h)$ mixes $d \gg K$ latent dimensions, destroying inter-class structure in the logits (open problem), so distil features instead.
  - FitNets: $\text{MSE}(F_T, \text{Reg}(F_S))$ with a regressor for the size mismatch, but the ideal regressor is unknown.
  - CRD: InfoNCE between teacher and student embeddings of the same $x$ against many negatives (~65K in class). Ranking: CRD ≫ FitNets > logit matching.
  - Adversarial distillation (discriminator fooled at 0.5) performs about like FitNets; OT/Wasserstein or Sinkhorn can replace KL.
  - What is distilled goes beyond accuracy (2023): students copy where teachers look, including adversarial weaknesses.
  - Logit KD underperforms because a smaller KL need not mean a correct prediction, KL is dominated by strong channels, the logits mix semantics, and the capacity gap; confidence penalties ($-\beta H$, threshold $\Gamma$, TSD) are other ways to soften outputs.
  - DOT keeps separate momentum buffers for CE and KD (three with DKD); Nesterov takes the gradient at the look-ahead point. FitNets trains in two stages (hint/guided layers, then CE + KD); AKD is a min–max with a discriminator on features.
  - Distilled students inherit the teacher's localization, adversarial weaknesses, transformation invariances and decision boundaries.

- **LLM distillation ([[#7. Distillation for LLMs|§7]])**
  - Differences from classical KD: tokenizers, vocabulary size (take the student's tokenizer as a subset of the teacher's), autoregression, and access (white box: full $p$ per token; grey box: top-$K$, renormalized; black box: text only).
  - Token level matches all $\lvert V\rvert$ probabilities per token; sequence level trains on the teacher's chosen tokens, one value per token.
  - Forward KL is support-seeking (covers every teacher token, averages modes); reverse KL is mode-seeking (no mass where the teacher has none). Forward KL equals the soft-label CE up to $-H(p)$.
  - The key choice is where the prefix comes from (dataset, teacher or student). Off-policy (teacher or dataset prefixes) uses forward KL, needs no student decoding and is fast, but suffers exposure bias; on-policy trains on the student's own samples and uses reverse KL. Your [[ATML Lec 23 (2).pdf|Lecture 23]] notes swap the labels; your friend's and [[ATML Lec 24.pdf|Lecture 24]] are standard.
  - Design loop: goal (token or sequence level) → prefixes (off or on) → supervision signal: text (CE, black box), probabilities (KL, grey/white), hidden states (MSE, white), evaluation scores (DPO-like or RL, black box).
  - Uses: initialize the student, prune then fine-tune on the teacher's signal, post-training distillation from a stronger model; generalization comes in the RL alignment stage.
  - The professor's framing: sequence outputs, $\lvert V\rvert \approx 10^5$ (rich dark knowledge even at $\rho = 1$), a 10–100× scale gap, and white/grey/black-box access. Uses: retrain after pruning, a cheaper pre-training signal, post-training. FKL vs RKL on $p = (0.5, 0.5)$, $q = (0.99, 0.01)$: 1.614 vs 0.637.

- **Inference-time cost ([[#8. Inference-Time Compression|§8]])**
  - Prefill reads the prompt in one pass: $\mathrm{TTFT} \approx \max(2DT_0/\pi, M_w/B)$, compute-bound for prompts beyond about $\pi/B$ tokens.
  - Decode is one pass per token and bandwidth-bound: $\mathrm{TPOT}(t) \approx (M_w + B_s\,t\,L\,m_{KV})/B$; your notes drop the $t$. Total time $\le \mathrm{TTFT} + T_1\,\mathrm{TPOT}(T_1)$.
  - Example: 14 GB weights, 0.5 MB/token. At 100 tokens the cache is 50 MB and the weights dominate (quantize); at 100K it is 50 GB, and 3.2 TB for 64 users: the KV cache is the bottleneck.
  - Levers: fewer bytes per step (quantize, smaller cache), fewer steps (speculative decoding), fewer layers per token (mixture of depths, not covered).
  - The professor's methods per lever: fewer KV reads, fewer cached or read tokens, fewer bits; speculative and lookahead decoding, LayerSkip; early exits, mixture of depths, token bypass.

- **KV-cache compression ([[#9. Compressing the KV Cache|§9]])**
  - Attention maps are sparse: attention sinks, locality along the diagonal, heavy hitters, and a long light tail; heads differ, so cache budgets can be uneven.
  - Eviction drops tokens for good: StreamingLLM keeps sinks plus a 1K–4K window; H2O keeps the largest accumulated scores $A_i$; a variant weights by $\lVert\vec v_i\rVert_2$.
  - Selection keeps everything and reads only what a query needs. Quest summarizes each 32–64-entry page by per-dimension min and max, bounds $\vec q^\top\vec k \le \sum_j\max(q_jm_j, q_jM_j)$, and reads the top-$K$ pages.
  - Clustering keys (k-means, ANN by dot product) assumes queries overlap keys, which your notes say never happens. Prefill selection avoids computing the full map for long prompts.
  - Sharing: linear attention drops the softmax and keeps one $d\times d$ state $S_t = S_{t-1} + \vec k_t\vec v_t^\top$, read as $\vec q_t^\top S_t$; gated delta attention adds a decay gate and a Kalman-like error correction.
  - Sinks exist because the softmax must put unused attention somewhere; patterns vary by head more than by layer. H2O keeps $b/2$ heavy hitters and $b/2$ recent tokens; eviction is fragile. Sparse prefill uses A-shape, vertical-slash and block-sparse patterns; trained sparse attention gates compressed, selected and window branches.
  - Compression, the fourth family: the cheapest token never enters the cache, so shrink the prompt.

- **Speculative decoding ([[#10. Speculative Decoding|§10]])**
  - A drafter proposes $\gamma$ tokens; the LLM checks all of them in one pass, keeping its own output distribution exactly.
  - Accept with $\min(1, p/q)$: only tokens the drafter is overconfident on can be rejected; the first rejection is replaced from the residual $\propto\max(0, p - q)$ and ends the round.
  - Example: A at $p = 0.5$, $q = 0.7$ is accepted 71.4% of the time; the draft B, C, A, … gives 8 tokens per LLM pass on average.
  - The acceptance rate is $1 - \mathrm{TV}(p, q)$, so the drafter is trained by distilling the LLM ([[#7. Distillation for LLMs|§7]]).
  - Lossless by construction (professor's check: $0.5 + 0$, $0.2 + 0.1$, $0.1 + 0.1$ recovers $p$), though not in practice with mismatched vocabularies; it is multi-token prediction without extra heads.
  - Bottleneck triangle: drafter accuracy, drafter latency, verification cost; the binding one depends on the regime. EAGLE works on these trade-offs; DUET drafts the answer from the reasoning trace.
