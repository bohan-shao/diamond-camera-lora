# Camera control in a diffusion world model

A local LoRA experiment on DIAMOND. Given four RGB frames and a sequence of horizontal camera commands, can an autoregressive diffusion model follow a reversal while preserving small visual details? See [the experiment report](REPORT.md), [online viewer](https://bohan-shao.github.io/diamond-camera-lora/) and [rollout video](results/comparison.mp4).

## Reproduce

Run from this directory. Python 3.12 was used. The first model load downloads one public checkpoint (about 52 MiB) unless it is already in weights/. The loader verifies the SHA-256 before using PyTorch's weights-only loader. No external dataset, game executable or cloud account is needed. To preserve the supplied measurements, do new runs in a copy of the folder.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Create the adapter locally before evaluation.
python train.py
python checks.py
python evaluate.py
python flow.py
python viewer.py
python demo.py
```

The numerical pipeline needs torch, numpy and Pillow. Video export also needs OpenCV with H.264 support. viewer.py generates an optional standalone Chinese HTML viewer. The English site loads one lossless PNG strip per scene and path. To regenerate only the HTML, run viewer.py with both output NPZs and the metrics files in results/. Training selects CUDA, then Apple MPS, then CPU. Exact results may depend on the backend and package versions. Training overwrites best.pt, training.json and config.json. Weights and logs are excluded. The tracked CSV and JSON files preserve measurements. Run `python build_demo.py` after evaluation to rebuild the online viewer assets.

## What is trained

- Frozen source: ChopperCommand checkpoint of [DIAMOND](https://huggingface.co/eloialonso/diamond/tree/5d4abca9af6ab1b3ab1c6fc228cacb7281130f7f/atari_100k/models). Only the 4,406,851-parameter denoiser is loaded. The policy and reward models are unused. No source game graphics or gameplay enter this dataset.
- Target: new layered cityscapes with static sky, 1 px distant and middle layers, 2 px foreground. All images are rendered in scenes.py. Occlusions and newly revealed columns make one global shift imperfect. Each scene has 16 frames. IDs 10000–10511, 20000–20023 and 30000–30063 are disjoint. For training, the horizontal direction flips at each transition with probability 0.2. Tokens 3 and 4 represent right and left camera moves. Each 5-frame window supplies 4 aligned transitions, including the one being predicted.
- LoRA changes the input/output convolutions, first encoder and last decoder blocks (including conditional linear projections), action embedding and conditioning MLP. Rank 8 capped by the number of output rows (3 at RGB output), scaling alpha/rank = 1. Matrix products are reshaped to original kernels. 115,601 trainable parameters, 2.62% of the frozen denoiser count. Zero-initialized B means the first forward pass reproduces the source network.
- Train with clean 4-frame contexts and one noisy target. EDM preconditioning, sigma_data=0.5, channel offset noise SD 0.3, log-normal noise (-0.4, 1.2), clipped to [0.002,20]. MSE on the preconditioned target. AdamW, peak LR 0.002, OneCycleLR (6% warmup), gradient clipping at 1.0, batch 6, 1,500 updates. Sample 9,000 windows with replacement from 6,144 possible training windows. The seed is 20261221 and the window generator seed is 512. No backpropagation through generated videos.
- Every 300 steps, score complete 12-frame return rollouts on the 24 validation scenes with noise seed 776. Lowest mean absolute error wins. Test never participates in selection.
- Evaluation uses the original three-evaluation Euler schedule, rho 7, sigma 5→0.002 then zero, starting from standard normal draws. Only the initial four frames come from the renderer. Each prediction becomes part of the next context. Noise seeds 713, 2027, 4401 are paired across methods. Every scene is tested both going straight and turning back after six steps. Half of scenes start in each direction. NPZ archives and viewer store seed 713 only. CSV covers all seeds.

## Controls and metrics

- Copy repeats the final context frame. The 1 px shift baseline moves the previous prediction according to each command, extending the boundary with the edge column. It knows the middle-layer speed. Reversed changes only future actions for LoRA and keeps the target and Gaussian draws fixed.
- Pixel MAE averages absolute RGB differences over all 12 frames on [0,1]. PSNR is computed per rollout from its RGB MSE (peak 1) and averaged in dB. Last MAE compares frame 12 to its true target. The return target exactly matches frame 0, so copying gives a perfect endpoint even though the camera never moves.
- Temporal delta MAE averages |(prediction[t] − prediction[t−1]) − (truth[t] − truth[t−1])|. The last observed frame anchors the first difference. This penalizes both incorrect motion and flicker. It does not isolate flicker.
- Direction uses horizontal block matching on rows 31–47 and columns 2–61 against the previous frame at offsets −2…2. A tie or zero is incorrect. This diagnostic uses the known horizontal motion and is specific to this renderer. Motion ratio compares mean absolute frame differences to truth. Sharpness ratio compares spatial total variation. Values near 1 are desirable but noise can raise both.
- summary.json reports method means and paired LoRA-minus-control differences as [mean, lower, upper]. Average over noise seeds per scene first. Bootstrap the same 64 scene indices across compared methods, 10,000 draws with seed 917 and percentile 95% intervals. These are conditional on a single trained adapter. Repeated deterministic controls in the CSV do not add independent samples.

## Files and attribution

- model.py implements LoRA, EDM training and autoregressive sampling. train.py, evaluate.py and checks.py contain the experiment and invariants. Training creates results/best.pt with only the adapter, rank and chosen step.
- The network definitions in diamond/ are from [Eloi Alonso et al.](https://github.com/eloialonso/diamond) under their [MIT license](diamond/LICENSE). The diffusion equations and sampler follow the same repository. [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6bdde0373d53d4a501249547084bed43-Abstract-Conference.html). The base checkpoint remains a separate download.

## Additional research checks

- flow.py is a post-hoc check on archived test frames (noise 713). It calculates the source pixel of each visible layer under the known integer camera shift. It excludes pixels outside the previous frame and pixels whose layer changed under the correspondence. The average RGB residual on all valid correspondences is computed per clip, then averaged by scene. This uses privileged renderer geometry for **evaluation only**. It verifies exact zero residual on the reference frames. See results/flow.csv.
- replicate.py runs two more training seeds (81 and 1729) sequentially on one CUDA GPU. Window order stays fixed. The program checks the byte hashes of all regenerated frames and commands against data_sha256.json before training. It evaluates the new LoRA models under the original protocol with inference batches of 16. The initial run used 8. Example Slurm submission from the project root with an existing environment is `sbatch --export=ALL,PYTHON="$(command -v python)" repeat.slurm`. Adapt the partition and QoS to the local cluster. Base weights should be downloaded before submitting. The tested CUDA environment used Python 3.13, torch 2.10.0+cu128, Pillow 12.1.1 and NumPy 2.2.6.
- audit.py checks all three adapters, all scene/seed combinations, the validation choice, saved frame errors and the temporal differences for the archived seed. It writes results/runs.json. Run it after evaluation and both replications.

## Viewer checks

Run `python summarize.py` to validate all three runs and regenerate the loss, validation and method summaries in `assets/traces.js`. The plot shows 50-step mean training losses on a logarithmic axis and validation rollout RGB MAE every 300 steps. All three validation minima occurred at step 1,500. The three-run option averages only LoRA. The reverse-action control uses the first training run. After evaluation, `python build_demo.py` repacks the local return and straight NPZ files into the interactive stills.
