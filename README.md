# 🔀 discrete-diffusion-error-correction

![Paper](https://img.shields.io/badge/arXiv-2605.26582-B31B1B.svg)
![Type](https://img.shields.io/badge/type-learning%20notes-8B5CF6.svg)

![License](https://img.shields.io/badge/license-MIT-green.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-orange.svg)

<p align="center">
  <img src="assets/slides/08-question.png" alt="The question, can useless moves correct errors? Random back and forth moves between states look useless, but the paper says they correct the errors of the model, so we need the right dose" width="100%">
</p>

---

## 📝 Project Description

In continuous diffusion, the trend is to remove randomness (DDIM, flow matching, rectified flows). In **discrete** diffusion a token cannot move a little, it jumps, and part of these jumps are back and forth moves that look useless. **[On the Error-Correcting Effects of Stochasticity in Discrete Diffusion](https://arxiv.org/abs/2605.26582)** (Yuan, Jeong and Aghazadeh, 2026) shows that these moves **repair the errors of the model**, and that the dose of randomness must be tuned. These notes follow the 10 minute talk I gave on the paper for the *Introduction to Generative Models* course (Institut Polytechnique de Paris), with my own test on MNIST, where the paper's sampler **DCRS** is the best or tied at every budget ([slides in PDF](presentation/GENAI%20-%20Error%20correction%20in%20discrete%20diffusion%20-%20v21.pdf), [5 page report](paper/main.pdf)).

---

## 🧭 Where the paper sits

**A diffusion model, in a discrete space, that trains nothing new and only changes the way we generate.**

![Where is the paper, among the six families of generative models it is a diffusion model, in a discrete data space, with three noises, uniform and masking tested on text with mixed results, and Gaussian tested on images with the best results](assets/slides/07-where-is-the-paper.png)

![Discrete noise on pixels, a data sample is corrupted three ways, uniform noise jumps to any level, Gaussian noise moves to a nearby level, absorbing noise turns pixels into a mask](assets/slides/06-discrete-noise.png)

<details>
<summary>🧮 <b>The forward process with the notation of the course</b></summary>

Each of the `L` positions takes one of `K` values. The forward process corrupts each position independently towards a reference law `π`, with a schedule that goes from `α₀ = 1` (data) to `α₁ = 0` (noise):

```
q(x_t | x_0) = Cat( α_t · x_0 + (1 − α_t) · π )
```

Uniform noise uses `π = 1/K`, masking uses `π = [M]` (a token becomes a mask and stays revealed once filled). The discretized Gaussian of D3PM is not of this form: a grey level only jumps to a nearby one.

</details>

---

## 🗺️ How it works

![Three ways to generate, tau-leaping keeps every back and forth move and is slow but repairs, DPF keeps only the net flow and is fast but mistakes stay, DCRS goes fast, jumps back with noise and goes again](assets/slides/13-three-samplers.png)

Generation runs the noise backwards, one jump at a time. **τ-leaping** keeps all the random moves, **DPF** removes the back and forth part to go faster, and **DCRS** (Discrete Churn and Restart Sampling) runs DPF and adds randomness only at one chosen place. The notes follow the five parts of the talk.

<p align="center">
  <img src="assets/slides/02-outline.png" alt="Outline, part 1 introduction to generative models, part 2 the paper with its theory and methods, part 3 the results on images and text, part 4 my own experiment, part 5 takeaways" width="60%">
</p>

<details>
<summary>🔁 <b>DCRS step by step</b></summary>

1. Start from pure noise and run fast DPF steps down to `t_min`.
2. **Restart**: jump back from `t_min` to `t_max` with the forward kernel. It costs no network call, since this kernel is known in closed form.
3. Inside the window, a **churn** pushes the state slightly forward before each step (`γ ≈ 10⁻³`).
4. Run DPF steps again down to `0`.

The restart corrects errors globally, the churn locally. Both come from continuous diffusion (the churn of EDM and Restart sampling).

</details>

---

## 1️⃣ The two errors

**A sampler makes two kinds of mistakes, and randomness helps with one while it hurts the other.**

![Discrete diffusion and its two errors, the discretization error dominates with few steps and randomness makes it worse, the model error dominates with many steps and randomness makes it better because old errors fade](assets/slides/09-two-errors.png)

<details>
<summary>📐 <b>Where each error comes from</b></summary>

The **discretization error** comes from finite time steps. An Euler step with rate `R` costs `O(Δt² ‖R‖²)`, so more random jumps mean more error, and it dominates with few network calls. The **model error** comes from the denoiser being imperfect. It dominates with many calls, and there randomness helps. The whole question is how much randomness to keep for a given budget, without retraining.

</details>

---

## 2️⃣ Redundant transitions

**Part of the flow between two states only swaps mass, and those swaps are what pushes an error back.**

![Redundant transitions, the stochastic kernel moves mass both ways between every pair of states, A sends 5 to B and B sends 3 back, which is slow but repairs mistakes, while DPF only sends the net 2, which is fast but mistakes stay](assets/slides/10-redundant-transitions.png)

> **A worked example.** `A` sends 5 units to `B`, `B` sends 3 back, so only 2 really move. If the model put too much mass in `A`, what `A` sends grows with its mass while what it receives does not, so the excess flows away. Without the swaps, nothing pushes it back.

<details>
<summary>🧮 <b>DPF and the dose ν</b></summary>

DPF keeps only the net flow, `R_DPF(x, y) = (R̂(x, y) − R(x, y))₊`, and still preserves the marginals. Any rate in detailed balance can be added back with a dose `ν ≥ 0`. In my code `ν = 0` is DPF and `ν = 1` gives back the full reverse rate, that is τ-leaping.

</details>

---

## 3️⃣ Contraction: how much error is left?

**Masking never goes back and forth, so it is the worst case of the lemma for forgetting an error.**

![Contraction, the max error left after one noise step, masking keeps 50 percent, uniform with 2 values at most 25 percent, uniform with 30,000 values at most 50 percent, all computed with Lemma 3.1, and Gaussian noise, outside the lemma, is measured by the paper between 2 and 72 percent](assets/slides/11-contraction.png)

<details>
<summary>📐 <b>Lemma 3.1, the contraction coefficient</b></summary>

The contraction coefficient `η_KL` is the largest share of an old error that survives one noise step (smaller is better). It is a proved formula, not a test. For masking, `η = α_{t|s}`. For uniform noise, `η ≤ K α² / ((K − 2) α + 2)`. Gaussian noise is outside the lemma, and the paper only brackets it (its Appendix B.5): between 2% (the worst of 1,000 random pairs) and 72% (the Dobrushin bound) at `t = 0.5`. Among the processes `x_t = α x_0 + (1 − α) π`, masking is the worst case. In reverse, a masked DPF step can even keep an error forever, since its coefficient equals 1 in the worst case.

</details>

---

## 4️⃣ The tradeoff

**More randomness forgets old errors, but asks more of a network that is not perfect.**

![The tradeoff, new error is at most A times old error plus B times model error, with DPF A is sigma plus one minus sigma times eta and B is one minus sigma, with the dose A is alpha times eta and B is alpha, so A goes down and B goes up, and the right dose sits between almost none and too much](assets/slides/12-tradeoff.png)

<details>
<summary>📐 <b>Theorem 3.3 in one line</b></summary>

```
TV(new) ≤ A_k · TV(old) + B_k · ε_k
```

`ε_k` is the error of the denoiser at step `k`, and `η = η_TV(p_{0|t_k})` the contraction of its step. For DPF, `A_k = σ_k + (1 − σ_k) η` and `B_k = 1 − σ_k`, where `σ_k` is the share of tokens that the step leaves as they are, so these errors stay. With the dose `ν`, `A_k = α_{t_{k+1}} η`: the `σ_k` part disappears and old errors shrink with `η`. But `B_k = α_{t_{k+1}}` is larger. No randomness is bad, too much is bad too.

</details>

---

## 📊 The paper's results

**DCRS shines on images and loses on text.**

![Results of the paper, with about 30 network calls DCRS is 68 percent better than DPF on CIFAR10 with Gaussian noise, but 18 percent worse than D3PM on text with uniform noise, and ReMDM is 14 percent worse than MDLM on text with masking, while on the toy data of the paper, 8 Gaussians coded as bits, randomness helps](assets/slides/14-paper-where.png)

![Results on images, Figure 1e of the paper, the FID against the number of network calls on CIFAR10 and CelebA for tau-leaping, DPF and DCRS](assets/slides/15-paper-how-much.png)

<details>
<summary>📄 <b>The numbers behind the bars</b></summary>

On CIFAR10, DCRS reaches an FID of 10.80 with 26 calls, against 33.66 for DPF with 32 calls. On CelebA, DCRS with 54 calls (15.90) beats τ-leaping with 512 calls (17.08). With 512 calls, τ-leaping still wins on CIFAR10 (6.09). On text at about 30 calls, more randomness hurts: a perplexity of 245 for DCRS against 208 for D3PM, and 225 for ReMDM against 197 for MDLM.

</details>

---

## 🔬 My test on MNIST

**One small network, three samplers, the same number of network calls.**

![My test, a small network learned to draw handwritten digits, from pure noise it is asked for a 3 with 16 calls, and tau-leaping, DPF and DCRS give three different sets of digits](assets/slides/16-my-test.png)

![How I score a 3, the Fréchet distance between generated and real digits goes from 2437 for a mess down to 8.5 for a clean 3, and real digits score 6](assets/slides/17-score.png)

![Backup slide, the Fréchet distance is d squared equals the squared distance between the means of the real and generated features plus the trace of the two covariances minus twice the square root of their product, the FID uses Inception features and my score uses the features of my digit classifier](assets/slides/26-backup-score.png)

![Result 1, the 3s, with Gaussian noise and 16 calls tau-leaping draws a mess and DCRS the cleanest 3s, and with masking tau-leaping and DPF give exactly the same images](assets/slides/18-digits.png)

![Result 2, quality against cost, for the three noises the score goes down with the number of calls and DCRS is the best or tied for every number of calls](assets/slides/19-cost.png)

![Result 3, the right dose, with Gaussian noise and 32 calls the weak network is best with the full dose of tau-leaping at 95, the good network is best with a quarter dose at 6.0](assets/slides/20-dose.png)

> **The best dose depends on the network.** A weak network makes big errors, so buying contraction is worth the extra discretization error. A good one only needs a little.

<details>
<summary>⚙️ <b>Setup</b></summary>

MNIST in 28 × 28 with 16 grey levels. A U-Net of 1.3M parameters, conditioned on the time and on the digit, one per noise, trained for 10,000 steps (a weak copy is saved after 400 steps). DCRS uses one restart with 40% of the calls inside the window. The score is a Fréchet distance on the features of a small digit classifier (99.2% accuracy), for 1000 digits, mean of 3 seeds. It plays the role of the FID but cannot be compared with published values.

</details>

<details>
<summary>📊 <b>Fréchet distance for every noise and budget</b> (lower is better, real digits score 6.0)</summary>

| Calls | Gaussian 8 | 16 | 32 | Uniform 8 | 16 | 32 | Masking 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| τ-leaping | 2437 | 424 | 37.5 | 478 | 53.6 | 12.6 | 159 | 36.4 | 13.5 |
| DPF | 399 | 51.0 | 12.7 | 192 | 25.8 | 10.1 | 159 | 36.4 | 13.5 |
| DCRS | **353** | **25.4** | **8.5** | **143** | **21.0** | **8.1** | **52.8** | **19.6** | **8.8** |

</details>

<details>
<summary>🎭 <b>Why DCRS still helps with masking</b></summary>

Masking has no back and forth flow, so the dose `ν` changes nothing, as the theory predicts. Yet DCRS still wins (52.8 against 159 at 8 calls), because a restart masks pixels again and lets the network draw them a second time. It is the only way to undo a revealed error.

</details>

<details>
<summary>🔁 <b>Reproduce every number</b></summary>

```bash
pip install -r requirements.txt

python experiment_train_gaussian.py    # ~15 min on a T4, writes outputs/models/ and mlruns/
python experiment_train_uniform.py
python experiment_train_masking.py
```

Then run `experiment_compare.ipynb` with `RUN = True` (about 40 min on a T4). Here the comparisons ran on two T4 GPUs on Kaggle with `src/kaggle/kaggle_run.py`. Logs are in `outputs/logs/`, curves in `mlflow ui`, and `python tools/supplement_results.py` rebuilds the tables and figures of the supplement from MLflow.

</details>

---

## 🚧 Limits

**The theory is an upper bound, and my test is small.**

![Limits, for the paper only an upper bound, Gaussian noise not proved, DCRS loses on text, tau-leaping wins with many calls, for my test a small network, digits only, my own score and not the real FID, and a restart tuned on a small grid](assets/slides/21-limits.png)

<details>
<summary>🔍 <b>One result against DCRS in my own test</b></summary>

With the good Gaussian network at 32 calls, a fixed dose `ν = 0.25` beats DCRS (6.0 against 8.5). The restart window was tuned on a grid of 14 candidates only, and the solver is first order everywhere.

</details>

---

## 🧠 Error correction in three lines

![Conclusion, randomness repairs because the sampler forgets old errors, but it has a price because the network adds new ones, and DCRS doses it with one restart at one place](assets/slides/22-conclusion.png)

![What it changes for generative models, randomness becomes a knob to tune like the learning rate, the same quality comes with fewer network calls, and the idea is the churn of EDM in continuous diffusion](assets/slides/23-what-it-changes.png)

---

## 📄 The report

**The same story in 5 pages, with the maths, the setup and the numbers ([PDF](paper/main.pdf)), plus a 5 page supplement ([PDF](paper/supplement.pdf)).**

<p align="center">
  <img src="assets/paper/page-1.png" alt="Page 1 of the report, title, abstract, and the introduction on where the paper sits among generative models and discrete diffusion with the notation of the course" width="80%">
</p>

<details>
<summary>📑 <b>Pages 2 to 5</b> (the method, the theory, the results of the paper and my experiment)</summary>

<p align="center">
  <img src="assets/paper/page-2.png" alt="Page 2 of the report" width="80%">
  <img src="assets/paper/page-3.png" alt="Page 3 of the report" width="80%">
  <img src="assets/paper/page-4.png" alt="Page 4 of the report" width="80%">
  <img src="assets/paper/page-5.png" alt="Page 5 of the report" width="80%">
</p>

</details>

<details>
<summary>📎 <b>The supplement</b> (figures of the talk, proof sketches, the full setup, every number with its spread over the seeds, the dose for the three noises)</summary>

<p align="center">
  <img src="assets/paper/supplement-1.png" alt="Page 1 of the supplement" width="80%">
  <img src="assets/paper/supplement-2.png" alt="Page 2 of the supplement" width="80%">
  <img src="assets/paper/supplement-3.png" alt="Page 3 of the supplement" width="80%">
  <img src="assets/paper/supplement-4.png" alt="Page 4 of the supplement" width="80%">
  <img src="assets/paper/supplement-5.png" alt="Page 5 of the supplement" width="80%">
</p>

</details>

---

<details>
<summary>📚 <b>My other learning notes</b></summary>

- [llm-harness](https://github.com/Thibault-GAREL/LLM_harness) (the agent loop that runs a trained model)
- [transformer-alternatives](https://github.com/Thibault-GAREL/Transformer_alternative) (what tries to replace attention once the KV cache stops fitting)
- [native-sparse-attention](https://github.com/Thibault-GAREL/Native_Sparse_Attention) (how DeepSeek makes attention read fewer tokens without losing quality)
- [types-of-generative-models](https://github.com/Thibault-GAREL/Type_of_Generative_models) (how the six families of generative models learn to create new data)

</details>

---

## 📖 Inspiration / Sources

These notes are based on:
- [On the Error-Correcting Effects of Stochasticity in Discrete Diffusion](https://arxiv.org/abs/2605.26582) (Yuan, Jeong and Aghazadeh, 2026, the paper)
- [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) (D3PM, Austin et al., 2021)
- [A Continuous Time Framework for Discrete Denoising Models](https://arxiv.org/abs/2205.14987) (τ-leaping, Campbell et al., 2022)
- [Formulating Discrete Probability Flow Through Optimal Transport](https://arxiv.org/abs/2311.03886) (DPF, Zhang et al., 2023)
- [Restart Sampling for Improving Generative Processes](https://arxiv.org/abs/2306.14878) (Xu et al., 2023)
- [Remasking Discrete Diffusion Models with Inference-Time Scaling](https://arxiv.org/abs/2503.00307) (ReMDM, Wang et al., 2025)
- The lectures of the *Introduction to Generative Models* course (A. Durmus and Y. Janati)

Notes written by me 😎, Thibault GAREL - [Github](https://github.com/Thibault-GAREL)
