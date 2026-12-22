# Camera control with DIAMOND and LoRA

[**Interactive demo**](https://bohan-shao.github.io/diamond-camera-lora/) · [Methods and reproduction](REPRODUCE.md) · [中文实验报告](REPORT.md) · [Training runs](results/runs.json)

Can a next-frame diffusion model follow a camera reversal while preserving the scene? I adapted the denoiser from [DIAMOND](https://github.com/eloialonso/diamond) with LoRA using procedural 64 × 64 cityscapes. The camera moves six steps, then returns. The model receives four observed frames and predicts 12 more autoregressively.

[![Reference, pretrained denoiser, LoRA and one-pixel translation](results/comparison.png)](https://bohan-shao.github.io/diamond-camera-lora/)

## Findings

**41.0% lower frame-difference MAE** relative to the commanded one-pixel shift baseline on the return path. Against a frozen-frame baseline the reduction was **21.4%**. The score averages 64 held-out scenes, three paired inference seeds and three training runs. The reference renderer moves the foreground twice as fast as the middle layer. One global shift cannot model this parallax.

| Return path | RGB MAE ↓ | Frame-difference MAE ↓ |
|---|---:|---:|
| Repeat last input | 0.03073 | 0.02148 |
| Commanded shift | 0.03201 | 0.02861 |
| LoRA, mean of three training runs | 0.02542 | 0.01688 |

**Why the end frame is misleading.** A frozen image has zero error at the return endpoint. In the [demo](https://bohan-shao.github.io/diamond-camera-lora/), compare the midpoint and the last frame, then switch to the straight path. Watch the windows and rooflines drift. The test covers short horizontal motion in synthetic data. It does not establish long-term memory or transfer to real game footage.

## Inspect training and failure cases

Use **Zoom** in the [demo](https://bohan-shao.github.io/diamond-camera-lora/) to compare the same 22 × 22 crop across all outputs. Follow the roofline from the midpoint back to the start. Mean frame-difference error improves while fine details still drift. The one-pixel shift has lower error on the final return frame than LoRA.

Switch **LoRA results** between the displayed run and all three runs. The table aggregates all three inference seeds for each training run. The interactive frames always use training seed 20261221 and noise seed 713. The training plots show the denoising loss, validation trajectory and selected checkpoint for each run.

| Training seed | Device | Frame-difference MAE ↓ | Validation log |
|---|---|---:|---|
| 20261221 | M4 | 0.01701 | [Trace](results/training.json) |
| 81 | A40 | 0.01660 | [Trace](replications/81/training.json) |
| 1729 | A40 | 0.01704 | [Trace](replications/1729/training.json) |

Run `python summarize.py` with a standard Python installation to rebuild the charts and check both claimed improvements against 64 × 3 paired observations per run. To generate your own adapter, install the [dependencies](requirements.txt) in a fresh checkout and run `python train.py`. The best validation checkpoint is saved to `results/best.pt`. Model weights are excluded from this repository.

## Experiment

- [Data](scenes.py) — 512 training, 24 validation and 64 test scenes with disjoint seeds. Moving layers uncover new pixels.
- [Adapter](model.py) — 115,601 trainable parameters over 4,406,851 frozen denoiser parameters. The adapters affect convolutional weights, conditioning projections and action embeddings.
- [Training](train.py) — 1,500 single-step denoising updates. Select the checkpoint on validation rollouts. The original run used Apple M4. [Two replications](replicate.py) ran on an NVIDIA A40 via Slurm.
- [Evaluation](evaluate.py) — paired noise, reversed-action control, copy and shift baselines. [Per-scene measurements](results/per_scene.csv) and [alignment diagnostic](results/flow.csv) are available for inspection.

Run `python -m http.server 8000` and open http://localhost:8000/ for precomputed comparisons without a GPU. The interactive frames use training seed 20261221 and inference seed 713. [Reproduction instructions](REPRODUCE.md) cover retraining and evaluation.

## Credits

Independent experiment by [Bohan Shao](https://bohan-shao.github.io/). Network modules from Eloi Alonso et al., [DIAMOND](https://github.com/eloialonso/diamond), retain the [upstream MIT license](diamond/LICENSE). The base checkpoint downloads separately. All displayed cityscapes come from the procedural renderer.
