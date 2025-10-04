# Exploring Diffusion Models for Generative Forecasting of Financial Charts, [arXiv](https://arxiv.org/abs/2509.02308)

### Taegyeong Lee, Jiwon Park, Kyunga Bang, Seunghyun Hwang, Ung-Jin Jang


This repository explores forecasting the **next candlestick chart image** from a current chart + instruction prompt (RSI/MACD), by fine-tuning an InstructPix2Pix diffusion pipeline and evaluating the generated images against ground truth charts. It also includes utilities to **collect Binance Futures data**, **render candlestick charts** with indicators, and **package paired datasets** (input/edited/prompt) into **Parquet** for training and evaluation.

---

## Contents

- `crawling_chart.py` — download BTCUSDT futures data from Binance and render sequential charts for dataset creation (input/edited pairs).
- `make_parquet.py` — build a **Parquet** dataset of (input image bytes, prompt, edited image bytes, filenames, indicators).
- `inference_batch.py` — run inference with **StableDiffusion InstructPix2Pix** + custom UNet checkpoint to generate next-step charts from prompts (RSI/MACD).
---
## Pretrained Checkpoint

We provide the fine-tuned **UNet checkpoint (checkpoint-28000)** on Google Drive for direct inference:

[Download checkpoint-28000 (Google Drive)](https://drive.google.com/file/d/12K0zlffajctoY2YVxXZXuIYuQBA05iGs/view?usp=sharing)

After downloading, place it somewhere accessible (e.g., `C:\checkpoints\checkpoint-28000\unet`) and update your script path:

---

## Overview

We treat time-series OHLCV windows as **images** (candles, volume, MA5/MA90). Given the current chart and an instruction prompt like:

```
Predict next candle. RSI is {value}, MACD is {value}
```

we generate an image for **n+3** (4-hour horizon in the default setup).  
The dataset pairs each **input image** with an **edited (ground-truth) image** containing a small evaluation marker (red = ≥+2%, blue = ≤−2%, black = otherwise).  

### Key ideas (from the paper)

- Fine-tune **Stable Diffusion 1.5** by freezing the VAE and training the **2D U-Net**; concatenate input & target latents along channels; condition with the instruction prompt via cross-attention.
- Evaluate generated images by reading the **marker’s RGB** to classify red/blue/black vs. ground truth.  
- Overall accuracy **68.89%** on the test set (class imbalance noted).

---

## Environment

- Python 3.10+
- GPU: 16GB+ VRAM recommended (8–12GB works for inference)
- Libraries:
  - `torch`, `diffusers`, `transformers`, `accelerate`, `xformers`
  - `pandas`, `numpy`, `pyarrow`, `pillow`, `matplotlib`, `tqdm`, `requests`

Install dependencies:

```bash
pip install torch diffusers transformers accelerate xformers \
            pandas numpy pyarrow pillow matplotlib tqdm requests
```

---

## 1) Collect data & render charts

`crawling_chart.py` (class `BinanceFuturesChart`) pulls **4h** BTCUSDT futures klines from Binance, computes **SMA5/SMA90**, **RSI**, **MACD**, and renders pairs of images:

- **input/**: n-th window, **no box**  
- **edited/**: (n+3)-th window, **with box** (color encodes ±2% rule)

Filenames embed metadata:

```
{index:06d}_{SYMBOL}_{start}_to_{end}_RSI{r}_MACD{m}.png
```

### Example

```python
if __name__ == "__main__":
    chart = BinanceFuturesChart('BTCUSDT')
    chart.generate_sequential_charts_for_parquet(
        start_date='2025-03-02',
        end_date='2025-08-01',
        interval='4h',
        window=40,
        step=1,
        save_dir='charts_btc_eval_all'   # creates input/ and edited/
    )
```

---

## 2) Package paired data into Parquet

`make_parquet.py` (class `ChartToParquet`) scans `{charts_dir}/input` and `{charts_dir}/edited`, matches pairs by filename index, parses RSI/MACD, converts **PNG → bytes**, and builds a Parquet table.

**Schema**
- `input_image`, `edited_image` (binary PNGs)
- `edit_prompt` (string): `Predict next candle. RSI is {rsi:.2f}, MACD is {macd:.2f}`
- `input_filename`, `edited_filename` (string)
- `input_rsi`, `input_macd`, `output_rsi`, `output_macd` (float64)
- `symbol` (string)

### Example

```python
if __name__ == "__main__":
    converter = ChartToParquet(
        charts_dir='charts_btc',                 # has input/ and edited/
        output_file='btc_chart_dataset.parquet'
    )

    df = converter.create_parquet_dataset()      # writes parquet
    if df is not None:
        converter.verify_parquet(sample_count=3) # integrity check
        converter.export_sample_images(num_samples=5)
```

---

## 3) Inference with InstructPix2Pix diffusion

`inference_batch.py` loads a fine-tuned **UNet** checkpoint and a **Stable Diffusion InstructPix2Pix** pipeline, then edits each input chart using the instruction prompt from the filename.

### Example

```python
run_generation(
    unet_path=r"C:\...\checkpoint-28000\unet",
    base_model="stable-diffusion-v1-5/stable-diffusion-v1-5",
    input_dir=r"C:\...\charts_btc_eval_all\input",
    output_dir=r"C:\...\generated_eval",
    steps=20,
    guidance_scale=2.0,
    image_guidance_scale=1.0,
    seed=1234
)
```

## Ground truth sample  
<img src="figures/gt_sample.png" height="600" alt="Image description">


## Generated sample  
<img src="figures/gen_sample.png" height="600" alt="Image description">
---

## Results (from the paper)

- **Accuracy**: 68.89% overall (538/781 correct)  
- **F1-scores**:  
  - Black: 81.59%  
  - Red: 33.96%  
  - Blue: 12.50%  
- **Conclusion**: Good at capturing overall patterns, weaker on rare ±2% events.

See **Figure 2** (p.4 of the paper) for qualitative examples comparing input → generated → ground truth.

---

## Folder Structure

```
charts_btc_eval_all/
  ├─ input/
  │   └─ 000000_BTCUSDT_...png
  └─ edited/
      └─ 000000_BTCUSDT_...png  # with marker
```

---

## Citing
If you use this code or the dataset generator, please cite:

```
@article{lee2025exploring,
  title={Exploring Diffusion Models for Generative Forecasting of Financial Charts},
  author={Lee, Taegyeong and Park, Jiwon and Bang, Kyunga and Hwang, Seunghyun and Jang, Ung-Jin},
  journal={arXiv preprint arXiv:2509.02308},
  year={2025}
}
```

## Acknowledgments

Supported by the **Brian Impact Foundation**, a non-profit organization dedicated to the advancement of science and technology.

---

## Quick Start

```bash
# 1) Generate charts from Binance
python crawling_chart.py

# 2) Build Parquet dataset
python make_parquet.py

# 3) Run diffusion inference
python inference_batch.py --unet_path "C:\...\checkpoint-28000\unet" \
    --base_model "stable-diffusion-v1-5/stable-diffusion-v1-5" \
    --input_dir "C:\...\charts_btc_eval_all\input" \
    --output_dir "C:\...\generated_eval" \
    --steps 20 --guidance_scale 2.0 --image_guidance_scale 1.0 --seed 1234
```
