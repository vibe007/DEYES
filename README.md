<p align="center"><img src="docs/media/logo.webp" width="480" alt="DEYES"></p>
<h3 align="center">Denoise Everything You Ever Saw</h3>
<p align="center">
  <a href="https://deyes-denoise.pages.dev/">Project page</a> · <a href="https://arxiv.org/abs/2612.41484">Paper</a> · <a href="https://huggingface.co/vv1233/DEYES"><b>Models</b></a> · <a href="https://uofi.box.com/s/xc6vp1pfci6vcj093byss6wb2fz8kpua"><b>Data</b></a> · <a href="https://deyes-webdemo.pages.dev/">WebGPU demo</a>
</p>

DEYES denoises Monte Carlo renderings. It fine-tunes a DINOv3 ConvNeXt to predict filter kernels from the noisy image,
depth, normals and albedo. Two models are released:

| model | backbone | reads | A40, 1920 × 1024, INT8 | download |
|---|---|---|---|---|
| **DEYES-default** | ConvNeXt-S | previous output, 3 past and 3 future frames | 199 ms | [fp32](https://huggingface.co/vv1233/DEYES/resolve/main/deyes_default.pt), [INT8](https://huggingface.co/vv1233/DEYES/resolve/main/deyes_default_qat.pt) |
| **DEYES-interactive** | ConvNeXt-T | previous output | 56 ms | [fp32](https://huggingface.co/vv1233/DEYES/resolve/main/deyes_interactive.pt), [INT8](https://huggingface.co/vv1233/DEYES/resolve/main/deyes_interactive_qat.pt) |

**Downloads**

- **Models:** [Hugging Face](https://huggingface.co/vv1233/DEYES) (copy on [Box](https://uofi.box.com/s/8dbyanmo9b3rs8c28a7y1wil7lejzoo7)), 0.7 GB, or run `scripts/download_weights.sh`.
- **Test data:** [Box](https://uofi.box.com/s/xc6vp1pfci6vcj093byss6wb2fz8kpua), the Mitsuba (46 GB) and RenderMan (103 GB for the paper's scores) sets; see [Test data](#test-data).
- **Training data:** [Noisebase](https://github.com/balintio/noisebase); see [Setup](#setup).

<p align="center"><a href="https://deyes-webdemo.pages.dev/"><img src="docs/media/monster_under_the_bed.webp" width="600" alt="Left: 4 samples per pixel. Right: denoised by DEYES."></a></p>
<p align="center"><sub>4 samples per pixel (left), denoised by DEYES (right). Try it in the browser: <a href="https://deyes-webdemo.pages.dev/">WebGPU demo</a>.<br>
Scene: <a href="https://www.blender.org/download/demo-files/">Monster Under The Bed</a> by Metin Seven, based on 2D concept art by Blake Stevenson, CC BY; scene adapted.</sub></p>

## Setup

Python 3.11. An NVIDIA GPU with CUDA 12.8 for training and full speed; the Blender demo also runs on M-series Macs.

```bash
pip install -r requirements.txt          # inference and training
pip install -r requirements-int8.txt     # + INT8: ModelOpt, ONNX, TensorRT, Triton
bash scripts/download_weights.sh
```

This puts `deyes_{default,interactive}.pt` (fp32), `deyes_{default,interactive}_qat.pt` (INT8) and, for training,
[NPPD](https://github.com/balintio/nppd)'s `perceptual_segm.pt` into `weights/`. By hand: download the four files from
[Hugging Face](https://huggingface.co/vv1233/DEYES) or [Box](https://uofi.box.com/s/8dbyanmo9b3rs8c28a7y1wil7lejzoo7) into `weights/` and run the script again; it keeps files that are there and checks all of them.

Training data and the Noisebase test sequences come from [Noisebase](https://github.com/balintio/noisebase), under its authors' terms:

```bash
export NOISEBASE_DATA=/path/to/noisebase
pip install noisebase
nb-download --data_path $NOISEBASE_DATA sampleset_test8_v1      # test, 2 / 4 / 8 spp (about 320 GB)
nb-download --data_path $NOISEBASE_DATA sampleset_test32_v1     # test, 32 spp
nb-download --data_path $NOISEBASE_DATA sampleset_v1            # training
```

## Inference

Check the installation (needs four test files, listed in the script):

```bash
python scripts/smoke_test.py --ckpt weights/deyes_default.pt --amp bf16
python scripts/smoke_test.py --ckpt weights/deyes_interactive.pt --amp bf16
```

Denoise and score test sequences (`--save-exr` writes the frames; without `--seqs` / `--frames`: the whole set, expected scores in
[`expected/scores.json`](expected/scores.json)):

```bash
python scripts/eval_noisebase.py --ckpt weights/deyes_default.pt     --spps 4 --seqs bistro1 --frames 16 --out results/default
python scripts/eval_noisebase.py --ckpt weights/deyes_interactive.pt --spps 4 --seqs bistro1 --frames 16 --out results/interactive
```

### Test data

Our test sets, for non-commercial use (each has its own `LICENSE.md` and credits):

- `mitsuba/`: 39 scenes, single frames, 1 to 512 spp, 46 GB. The reference is the mean of 12 to 94 renders at 1024 spp.
- `renderman/`: 8 sequences of 96 frames, 1 to 512 spp, 232 GB in `core/` (103 GB for the sample counts of the paper). Rendered with RenderMan.

Open the [dataset folder](https://uofi.box.com/s/xc6vp1pfci6vcj093byss6wb2fz8kpua) in a browser, download the archives you need and the files next to them, then check and unpack:

```bash
cd mitsuba                                                  # your download, with the archives in scenes/
sha256sum -c --ignore-missing ARCHIVES.SHA256SUMS
export MITSUBA_DATA=/path/to/mitsuba RENDERMAN_DATA=/path/to/renderman
mkdir -p $MITSUBA_DATA && for f in scenes/*.tar; do tar -xf $f -C $MITSUBA_DATA; done
bash ../renderman/fetch_paper_subset.sh local ../renderman $RENDERMAN_DATA
```

```bash
python scripts/eval_mitsuba.py --ckpt weights/deyes_default.pt --root $MITSUBA_DATA --spps 4 --out results/default
python scripts/eval_renderman.py --ckpt weights/deyes_default.pt --root $RENDERMAN_DATA --mode warm --rungs 4 --out results/default
```

### INT8

Build a TensorRT engine for your GPU and frame size (up to about 15 minutes), then pass it to the same script:

```bash
python scripts/fast_build.py --qat weights/deyes_interactive_qat.pt --name interactive --hw 1024x1920
python scripts/fast_build.py --qat weights/deyes_default_qat.pt     --name default     --hw 1024x1920

python scripts/eval_noisebase.py --ckpt weights/deyes_interactive.pt --engine engines/interactive_1024x1920.plan \
    --spps 4 --seqs bistro1 --frames 16 --out results/interactive_int8
python scripts/eval_noisebase.py --ckpt weights/deyes_default.pt --engine engines/default_1024x1920.plan \
    --engine-cold engines/default_cold_1024x1920.plan --spps 4 --seqs bistro1 --frames 16 --out results/default_int8
```

`scripts/bench_latency.py` measures the latency. For other runtimes, `scripts/export_onnx.py` writes fp32 and INT8 ONNX graphs
([docs/onnx.md](docs/onnx.md)).

### Your own renders

```python
from deyes.denoiser import Denoiser
den = Denoiser('weights/deyes_default.pt', amp='bf16')
for i, out in den.denoise_sequence(frames, spp=4, render_hw=(H, W)):    # out: [1,3,H,W] linear radiance
    ...
```

`frames` yields one dictionary per frame; [`deyes/buffers.py`](deyes/buffers.py) lists its entries, and
[`demo/blender/compare.py`](demo/blender/compare.py) builds them from Blender passes. Render with a pixel filter of at most 1 pixel.

**Blender 5.x:** part of the rough reflections moved from the Denoising Albedo pass to a new one, which costs DEYES 0.1 to 0.4 dB in our demo scene. To come close to 4.5, add
`Denoising Specular Albedo` where `Denoising Roughness ** 2 > 0.075`, as `albedo()` in `compare.py` does.

## Blender demo

Render a small animated scene ([`make_scene.py`](demo/blender/make_scene.py), no external assets) with Blender 4.5 LTS or 5.2 LTS, denoise it with Blender's
OIDN and OptiX and with DEYES, and compare them (also runs on M-series Macs, without OptiX, and slowly without a GPU):

```bash
blender -b -P demo/blender/make_scene.py -- --out renders/scene.blend
CUDA_VISIBLE_DEVICES=0 blender -b renders/scene.blend -P demo/blender/render.py -- --out renders --spps 1 4 --ref-spp 4096 --frames 0-7
python demo/blender/compare.py --render renders --spps 1 4
```

All 72 frames (leave out `--frames`), Blender 4.5, PSNR in dB against 4096 spp:

| | 1 spp | 4 spp | 16 spp |
|---|---|---|---|
| Noisy | 14.06 | 23.32 | 30.45 |
| Blender OIDN | 30.68 | 35.56 | 38.60 |
| Blender OptiX | 31.51 | 35.18 | 38.50 |
| DEYES-interactive | 32.73 | 35.81 | 38.67 |
| DEYES-default | 33.35 | 36.61 | 39.18 |

## Training

The encoder starts from DINOv3 weights, which are gated: accept the license on the Hugging Face pages of
`facebook/dinov3-convnext-{small,tiny}-pretrain-lvd1689m`, then `huggingface-cli login`.

```bash
python train.py --config configs/default.yaml     --exp-dir runs/default
python train.py --config configs/interactive.yaml --exp-dir runs/interactive
python scripts/make_release_ckpt.py runs/default/ckpt_last.pt weights/my_default.pt
```

One GPU, 30,000 steps: on an A40, 37 hours and 47 GB for DEYES-default, 22 hours and 14 GB for DEYES-interactive. With less memory, use smaller
micro-batches: `--set batch_size=8 warm_micro=4` trains DEYES-interactive in 6 GB. INT8 fine-tuning (1500 steps):

```bash
python scripts/qat.py --config configs/default.yaml     --ckpt weights/deyes_default.pt     --out runs/default_qat.pt
python scripts/qat.py --config configs/interactive.yaml --ckpt weights/deyes_interactive.pt --out runs/interactive_qat.pt
```

## License

Code: [Apache 2.0](LICENSE); parts are adapted from Noisebase and NPPD (see [NOTICE](NOTICE)). Weights, including the INT8 and ONNX forms:
[DINOv3 License](LICENSES/DINOv3.md), because they are fine-tuned from DINOv3. Built with DINOv3.

## Citation

```bibtex
@misc{vavilala2026deyesdenoisesawpretrained,
      title={DEYES: Denoise Everything You Ever Saw: Pretrained Visual Priors for Spatiotemporal Monte Carlo Denoising},
      author={Vaibhav Vavilala and D. A. Forsyth},
      year={2026},
      eprint={2612.41484},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.41484},
}
```
