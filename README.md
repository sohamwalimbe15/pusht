# Push-T Imitation Learning: Action Chunking, Diffusion and Uncertainty-Aware Policies

I trained and compared five imitation-learning policies on the Push-T benchmark, all from scratch in PyTorch. They share one backbone (ResNet18 plus a transformer) and learn from the same 206 human demonstrations. The main question: can a policy tell when it is unsure, and does that help?

<img src="assets/uncertainty_on_board.png" alt="Predicted path and uncertainty on the board" width="45%" />

---

## What's in here

Every policy predicts a chunk of 16 future actions from a 96x96 image and the agent position.

- **ACT:** the action-chunking transformer baseline. It is deterministic, so it has no uncertainty.
- **Diffusion policy:** DDPM training with DDIM sampling for speed.
- **Masked diffusion (Gaussian head):** predicts a mean and variance for each future step and is trained with negative log-likelihood. At test time it fills in the chunk over a few passes, committing the most confident (lowest-variance) steps first.
- **Autoregressive Gaussian policy:** a causal mask over the 16 action steps, so step *t* only sees steps before it. Same Gaussian output.
- **K=3 mixture heads:** a version of both new models with 3 Gaussian components, meant for demonstrations that have more than one way to do the job.

Training and evaluation are resumable, so a Colab disconnect doesn't lose work. Checkpoints, the data cache and cached results all live on Google Drive.

---

## Results

Mean max coverage reward over 50 simulator seeds. Every method sees the same seeds, so comparisons are paired. Error bars are standard error.

<img src="assets/results.png" alt="Mean max reward per method" width="60%" />

| method | mean max reward | success rate |
|---|---|---|
| ACT | 0.735 | 4% |
| Diffusion (DDPM) | 0.749 | 12% |
| Masked, K=1 | 0.752 | 20% |
| Masked, K=3 | 0.811 | 20% |
| **Autoregressive, K=1** | **0.815** | 18% |
| Autoregressive, K=3 | 0.672 | 4% |

The autoregressive model beats ACT by 0.080 ± 0.061. That is about 1.3 standard errors, so it points the right way but I wouldn't call it a clear win. The mixture head helped the masked model (+0.060) and hurt the autoregressive one (-0.143).

### Watch them play

Each GIF is one episode from the same starting position (seed 1003). Max reward reached: ACT 0.87, Diffusion 0.93, Masked K=1 0.91, Autoregressive K=1 0.85, Masked K=3 0.92, Autoregressive K=3 0.98. One episode is just an illustration, not a ranking. The blue dot is the agent, the grey T is the block and the green T is where it needs to go.

| ACT | Diffusion | Masked K=1 |
|---|---|---|
| <img src="assets/rollout_act.gif" width="250"/> | <img src="assets/rollout_diffusion.gif" width="250"/> | <img src="assets/rollout_masked_k1.gif" width="250"/> |

| Autoregressive K=1 | Masked K=3 | Autoregressive K=3 |
|---|---|---|
| <img src="assets/rollout_ar_k1.gif" width="250"/> | <img src="assets/rollout_masked_k3.gif" width="250"/> | <img src="assets/rollout_ar_k3.gif" width="250"/> |

---

## Does the uncertainty mean anything?

Partly.

- **It grows along the chunk.** Steps further in the future are less certain, and the actual error grows with them.
- **It correlates with error.** On held-out frames, the spread of sampled chunks tracks the real error (Spearman 0.48 to 0.60 across methods).
- **It is overconfident.** For the masked K=1 model, the true action lands within 1 sigma only 50 to 67% of the time. A well-calibrated Gaussian would give 68%.
- **It does not predict failure.** Averaged over an episode, the model's uncertainty has essentially no link to whether the episode succeeds (Spearman +0.03, p = 0.85).

<img src="assets/spread_vs_horizon.png" alt="Spread and error across the chunk" width="100%" />
<img src="assets/calibration_masked_k1.png" alt="Calibration of the masked K=1 model" width="100%" />

---

## Robustness to visual changes

The policies were trained with one fixed green T goal. I changed what is drawn, without changing the physics or the scoring, and re-ran 30 seeds per condition.

<img src="assets/robustness_conditions.png" alt="The four conditions" width="80%" />

- **triangle:** the goal is drawn as a triangle.
- **colour:** the goal T is drawn in another colour.
- **two_T:** a second T goal appears and either one counts.

<img src="assets/robustness_reward.png" alt="Reward under each change" width="70%" />

Everything gets worse. The recolour is the most damaging: reward falls from roughly 0.7 to 0.8 down to about 0.1 for every method, even though only the colour changed. So the policies do use the goal marker, which I didn't expect. The autoregressive K=3 model held up best (almost no drop on the triangle).

The uncertainty barely reacts. For most methods the predicted spread stays flat across conditions, and a simple detector built on it cannot tell a changed board from the original (AUROC about 0.5). So in this setup, the policies fail without knowing they are failing.

<img src="assets/robustness_uncertainty.png" alt="Uncertainty under each change" width="70%" />

---

## Repository structure

```text
├── assets/                   # figures and rollout GIFs used in this README
├── notebooks/
│   └── pusht_policies.ipynb  # everything: data, models, training, evaluation, analysis
├── requirements.txt
└── README.md
```

## Running it

The notebook is written for Google Colab with a GPU, and it saves everything to `MyDrive/pusht/` on your Google Drive. It will not run as-is on a local machine because the paths and Drive mounting are Colab-specific.

1. Open `notebooks/pusht_policies.ipynb` in Colab and switch the runtime to GPU.
2. Run sections 0 to 5 (about 2 minutes). This installs the packages, builds the data cache from the LeRobot `pusht` dataset the first time, and defines the training and evaluation code.
3. Run the section you want. Training cells skip themselves if a run already finished, and resume from the last checkpoint if it was interrupted.

If you want to install the packages by hand instead:

```bash
pip install -r requirements.txt
```

## Limits

- Results are from a single training run per model, on 20 held-out demonstrations and 30 to 50 evaluation seeds. Differences of a few hundredths are within noise.
- The robustness tests only change how the goal is drawn, not the dynamics.
- Checkpoints and raw results are not in this repo because of size.
