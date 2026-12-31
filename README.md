<p align="center">
  <img src="data/banner.png" alt="OCRZoo: an owl made of letters next to the model families CTC, attention, transformer, VLM and packages" width="800"/>
</p>

<div align="center">

# OCRZoo

[![Documentation](https://img.shields.io/github/actions/workflow/status/wagnerp4/OCRZoo/docs.yml?label=docs&color=22863a)](https://wagnerp4.github.io/OCRZoo/)
[![Python](https://img.shields.io/badge/python-3.10%2B-22863a?logo=python&logoColor=ffffff)](https://www.python.org/downloads/)
[![License](https://img.shields.io/github/license/wagnerp4/OCRZoo?color=22863a)](https://github.com/wagnerp4/OCRZoo/blob/main/LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/wagnerp4/OCRZoo?color=22863a)](https://github.com/wagnerp4/OCRZoo/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/wagnerp4/OCRZoo?color=22863a)](https://github.com/wagnerp4/OCRZoo/network/members)
[![GitHub Contributors](https://img.shields.io/github/contributors/wagnerp4/OCRZoo?color=22863a)](https://github.com/wagnerp4/OCRZoo/graphs/contributors)

**Distilling a zoo of OCR models into the best lightweight OCR that runs anywhere and reads anything**

Every OCR model family (CTC, attention, transformer, VLM, OCR packages) is benchmarked here on the same data, metric and devices, and serves as a teacher for one small student model.

</div>

## Goals

**Main quest: distil the zoo.** Benchmark every OCR model family on the same data, metric and devices, then use the best of them as teachers for one small student that runs on any CPU, GPU, phone or browser and reads scene text, documents and handwriting.

**Side quest: our own architecture.** OCRZoo is not only a wrapper around existing models. Alongside distillation we design new lightweight recognisers that build on what the zoo shows works, and test them under the same protocol. Open directions:
- linear-time encoders (state-space or gated convolution) for long and variable-length lines, where today's small models fail past about 35 characters;
- compositional output layers (base character + diacritic) for large and accented character sets;
- architectures that keep the gains of training-only decoders at inference cost zero;
- designs chosen by measured latency on CPU, Apple GPU / Neural Engine and the browser, not by parameter count alone.

## Results

### Scene-text recognition: the zoo at a glance

<!-- results:start -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="data/results_dark.png">
  <img src="data/results_light.png" alt="Scatter plot of Union14M accuracy against parameters; the table below has the values" width="850">
</picture>

Best model of each family, plus the best one under 10 M parameters:

| Model | Family | Params (M) | Common | Union14M | OST | Training data | Published in |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| MDiff4STR-B | Transformer | 31.9 | 97.42 (97.3) | 88.73 (88.7) | 84.06 (84.3) | Union14M-L-Filter | [19] |
| SVTRv2-B | CTC | 19.8 | 96.66 (96.6) | 86.33 (86.3) | 80.07 (80.0) | Union14M-L-Filter | [1] |
| TRBA | Attention | 49.8 | 95.99 (95.7) | 84.44 | 72.39 | real, PARSeq mix † | [20] |
| PARSeq-Ti | Transformer | 6.0 | 95.34 | 83.04 | 73.76 | real, PARSeq mix † | — |
| GOT-OCR2 \* | VLM | 560.5 | 92.33 | 66.83 | 58.00 | not published | — |
| PP-OCRv6 medium | Package | 19.1 | 93.27 | 63.66 (63.4) | 63.08 | not published | [21] |

<details>
<summary>All 29 models</summary>

| Model | Family | Params (M) | Common | Union14M | OST | Training data | Published in |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| MDiff4STR-B | Transformer | 31.9 | 97.42 (97.3) | 88.73 (88.7) | 84.06 (84.3) | Union14M-L-Filter | [19] |
| OpenOCRv2-AR | Transformer | 36.7 | 96.34 | 88.63 (88.6) | 77.44 | multilingual † | [21] |
| PARSeq-S | Transformer | 23.8 | 96.70 (96.7) | 88.21 | 79.82 | real, PARSeq mix † | [20] |
| IGTR-AR-PT | Transformer | 24.1 | 97.41 (97.4) | 87.67 (88.0) | 86.49 (86.5) | synthetic, then Union14M-L-Filter | [3], [19] |
| MDiff4STR-S | Transformer | 18.9 | 96.44 (96.4) | 87.20 (87.2) | 81.44 (81.4) | Union14M-L-Filter | [19] |
| IGTR-PD-PT | Transformer | 24.1 | 97.26 (97.2) | 86.88 (87.2) | 85.89 | synthetic, then Union14M-L-Filter | [3] |
| IGTR-AR | Transformer | 24.1 | 96.73 (96.5) | 86.36 (86.6) | 81.64 | Union14M-L-Filter | [3] |
| SVTRv2-B | CTC | 19.8 | 96.66 (96.6) | 86.33 (86.3) | 80.07 (80.0) | Union14M-L-Filter | [1] |
| SMTR | Transformer | 15.8 | 95.82 (95.9) | 85.07 (85.2) | 73.05 | Union14M-L-Filter | [3] |
| IGTR-PD | Transformer | 24.1 | 96.43 (96.2) | 84.91 (85.2) | 79.39 | Union14M-L-Filter | [3] |
| TRBA | Attention | 49.8 | 95.99 (95.7) | 84.44 | 72.39 | real, PARSeq mix † | [20] |
| SVTRv2-S | CTC | 11.2 | 96.15 (96.1) | 83.80 (83.7) | 74.83 (78.0) | Union14M-L-Filter | [1] |
| PARSeq-Ti | Transformer | 6.0 | 95.34 | 83.04 | 73.76 | real, PARSeq mix † | — |
| ABINet | Transformer | 36.9 | 96.14 (96.0) | 81.45 | 78.66 | real, PARSeq mix † | [20] |
| ViTSTR-S | Transformer | 21.4 | 94.67 (94.6) | 79.29 | 71.25 | real, PARSeq mix † | [20] |
| SVTRv2-T | CTC | 5.1 | 94.82 (94.8) | 78.53 (78.8) | 67.61 (71.4) | Union14M-L-Filter | [1] |
| OpenOCRv2-CTC | CTC | 22.0 | 94.79 | 78.45 (78.5) | 70.49 | multilingual † | [21] |
| GOT-OCR2 \* | VLM | 560.5 | 92.33 | 66.83 | 58.00 | not published | — |
| PaddleOCR-VL-1.5 \* | VLM | 905.6 | 86.33 | 66.00 | 39.50 | not published | — |
| PP-OCRv6 medium | Package | 19.1 | 93.27 | 63.66 (63.4) | 63.08 | not published | [21] |
| PP-OCRv5 server | Package | 21.1 | 87.70 | 47.34 | 46.05 | not published | — |
| PP-OCRv5 mobile (en) | Package | 1.9 | 88.19 | 44.58 | 48.30 | not published | — |
| TrOCR-base-STR | Transformer | 333.9 | 92.83 (92.8) | 40.72 | 79.62 | synthetic + STR training sets | [16] |
| CRNN | CTC | 8.4 | 88.61 (88.5) | 40.04 | 52.36 | real, PARSeq mix † | [20] |
| docTR PARSeq | Package | 23.8 | 77.50 | 24.48 | 49.57 | not published | — |
| docTR CRNN | Package | 15.8 | 74.49 | 21.78 (21.7) | 43.92 | not published | [21] |
| docTR ViTSTR-S | Package | 21.4 | 73.78 | 19.83 | 44.64 | not published | — |
| EasyOCR (en) | Package | 3.8 | 55.99 | 15.90 (15.9) | 20.92 | not published | [21] |
| docTR VIPTR-Ti | Package | 3.3 | 60.67 | 13.78 | 28.46 | not published | — |

</details>

Word accuracy (%) after the 36-character normalisation. Union14M is the mean of six subsets, without General. **In brackets: the published value** for the same released weights, averaged over the same subsets; no brackets means we found none. PARSeq's paper [20] reports the mean of several training runs, and [21] normalises the text slightly differently. † Trained on public datasets that Union14M also draws from, so some of its test images may have been seen in training; we have not checked the overlap. \* Slow model, scored on a fixed random sample of up to 100 crops per set, so ±2 points or more. Generated by `scripts/update_results.py` from `results/str/`.
<!-- results:end -->

### What the zoo shows

Based on the table above, December 2026.

- **The common benchmark is nearly saturated.** 14 models score 95–97.5 % on it, but the same models spread over 81–89 % on Union14M and 72–86 % on OST. Compare models on the hard sets.
- **Rotated text separates models most.** On Union14M's multi-oriented subset the OCR packages read 0–18 % of the words and TrOCR 16 %; the attention and transformer models trained on real scene text read 76–93 %. To read such text, a package would need a text-angle step before its recogniser.
- **An architecture's name says little; the released weights decide.** PARSeq reaches 88.2 % on Union14M with the original weights and 24.5 % with docTR's, at the same size. Training data is the likely reason, but docTR does not publish its own.
- **Synthetic pretraining helps most with hidden text.** For IGTR it adds 4.9–6.5 points on OST and 1.3–2.0 on Union14M.
- **Size alone does not buy accuracy on word crops.** TrOCR (334 M) and the two VLMs (561 M and 906 M) score 41–67 % on Union14M; PARSeq-Ti scores 83 % with 6 M. TrOCR does reach 79.6 % on OST, close to the best models: OST hides parts of words from the common test sets, whose training sets TrOCR was fine-tuned on, so it says little about rotated or curved text. Part of the VLM gap comes from the task: on salient crops PaddleOCR-VL returned the right word plus neighbouring text in 43 of 100 cases, which counts as wrong here. GOT-OCR2's errors on rotated words are real misreadings.
- **The numbers reproduce.** Common and Union14M averages are within 0.4 points of the published values wherever we found them. OST for SVTRv2-T and SVTRv2-S is 3–4 points lower.

**For the student model:** MDiff4STR-B (best on Union14M) and IGTR-AR-PT (best on OST) are the first teachers to try; both were trained on Union14M-L-Filter, so they avoid the possible test overlap marked † above. The small models to beat are PARSeq-Ti (6.0 M, 83.0 %) and SVTRv2-T (5.1 M, 78.5 %, a CTC model that needs one forward pass).

### Scene-text recognition: SVTRv2-T reproduced

Word accuracy (%) after the standard 36-character normalisation (lowercase, letters and digits only); suite scores are arithmetic means. "Paper" is SVTRv2 Table 3 [1]. OCRZoo evaluates the released checkpoint with its own data loaders and metrics (`python -m ocrzoo.cli.eval_str`) on an Apple M-series CPU (PyTorch 2.16). The CTC head is the deployed model; the SMTR head is the guidance decoder used only in training, run here for comparison.

| Suite | Set | n | OCRZoo CTC | OCRZoo SMTR | Paper |
| --- | --- | ---: | ---: | ---: | ---: |
| Common | IIIT5K | 3,000 | 98.70 | 98.40 | 98.6 |
|  | SVT | 647 | 96.60 | 96.29 | 96.6 |
|  | IC13 | 857 | 98.02 | 97.90 | 98.0 |
|  | IC15 | 1,811 | 88.40 | 88.18 | 88.4 |
|  | SVTP | 645 | 90.70 | 89.61 | 90.5 |
|  | CUTE80 | 288 | 96.53 | 96.88 | 96.5 |
|  | **Average** |  | **94.82** | **94.54** | **94.78** |
| Union14M-Benchmark | Curve | 2,426 | 83.64 | 87.26 | 83.6 |
|  | Multi-Oriented | 1,369 | 75.46 | 86.12 | 76.0 |
|  | Artistic | 900 | 70.78 | 72.00 | 71.2 |
|  | Contextless | 779 | 81.77 | 79.33 | 82.4 |
|  | Salient | 1,583 | 77.01 | 80.10 | 77.2 |
|  | Multi-Words | 824 | 82.52 | 80.83 | 82.3 |
|  | General | 399,354 | 80.92 | — ‡ | 80.7 |
|  | **Average** |  | **78.87** | — ‡ | **79.05** |
| OST | Weak / Heavy | 2,416 / 2,416 | 76.57 / 58.65 | 77.07 / 59.31 | — |
|  | **Average** |  | **67.61** | **68.19** | 71.4 * |
| Other | WordArt | 1,511 | 81.60 | 81.93 | — |
|  | IC13-1015 / IC15-2077 | 1,015 / 2,077 | 97.93 / 87.24 | 97.73 / 86.90 | — |
| LTB (long text) | 26–35 chars | 3,376 | 44.31 (47.84 †) | 6.87 § | 47.8 |
|  | 36–55 / ≥ 56 chars | 1,147 / 266 | 10.90 / 0.00 | 0.00 / 0.00 | — |

Deployed model (CTC head): 5.13 M parameters, 17.8 ms per image at batch size 1 (CPU).

\* The checkpoint's own result file reports OST 67.26, so the paper value likely comes from another checkpoint.

† With the test-time aspect-ratio cap raised from 12 to 25 (cap 16: 47.19, cap 40: 47.72). Past 35 characters accuracy drops to 25.81 (36–55 chars) and 1.13 (≥56 chars) at cap 25.

‡ Union14M-General (399k images) was not run for the SMTR head, so it has no Union14M average; over the other six subsets it scores 80.94 against 78.53 for the CTC head.

§ The SMTR head decodes at most 25 characters, so it cannot read longer text.

### Released checkpoints reproduced

Same protocol, released checkpoints; paper values [1] or the OpenOCR README [3] in brackets. SVTRv2 rows use the CTC head (T on CPU, the rest on MPS). SMTR [12] is autoregressive; MDiff4STR [19] decodes by iterative masked diffusion.

| Model | Params (M) | Common | U14M, 6 subsets ‖ | OST | WordArt | LTB 26–35 (cap 12) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVTRv2-T | 5.13 | 94.82 (94.78) | 78.53 (78.78) | 67.61 (71.4) | 81.60 | 44.31 (47.8) |
| SVTRv2-S | 11.25 | 96.15 (96.13) | 83.80 (83.73) | 74.83 (78.0) | 84.45 | 44.61 (47.57) |
| SVTRv2-B | 19.76 | 96.66 (96.57) | 86.33 (86.32) | 80.07 (80.0) | 85.84 | 47.10 (50.23) |
| SMTR ¶ | 15.82 | 95.82 (95.9) | 85.07 (85.23) | 73.05 | 85.11 | — § |
| MDiff4STR-S | 18.89 | 96.44 (96.38) | 87.20 (87.20) | 81.44 | 87.43 | — § |
| MDiff4STR-B | 31.93 | 97.42 (97.3) | 88.73 (88.72) | 84.06 | 87.89 | — § |

‖ Union14M without General (run only for T, see above); the paper value in brackets is the mean of the same six published subsets. SVTRv2-S/B and MDiff4STR-S/B match every published subset within ±0.3, SVTRv2-T within ±0.7. LTB is lower than published at the config's aspect cap of 12, as measured for T above. OST for T and S stays below the paper, B matches.

§ SMTR and MDiff4STR decode at most 25 characters in standard inference, so they score near 0 on LTB here; SMTR's published 51.0 uses its separate long-text inference, not yet implemented.

¶ SMTR's own test resize (`RatioDataSet`) differs from the one OCRZoo implements (`RatioDataSetTVResize`); its average matches, but individual Union14M subsets differ by up to ±3.7.

### Runs anywhere: export and latency

`python -m ocrzoo.cli.export_bench` exports each CTC model to ONNX (dynamic, plus one static graph per input shape, also in float16, for Core ML through ONNX Runtime), checks every backend on IIIT5K and times batch-1 inference without pre- or post-processing (median of 300 runs after warm-up). Cells are ms at 32×128 / 32×256 input. Apple M5 Pro laptop on a weak 22 W charger, macOS 27.2.1, other jobs running.

| Model | IIIT5K acc. (n) | PyTorch CPU | ONNX Runtime CPU | PyTorch MPS | Core ML fp32 | Core ML fp16, Neural Engine | Core ML fp16, all units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SVTRv2-T (5.1 M) | 98.70 (3,000) | 8.9 / 14.7 | 8.0 / 14.4 | 3.7 / 5.5 | 3.6 / 5.5 | 1.0 / 2.1 | 1.0 / 2.1 |
| SVTRv2-S (11.2 M) | 99.13 (3,000) | 12.6 / 20.8 | 12.3 / 21.7 | 6.3 / 7.1 | 3.2 / 9.3 | 1.4 / 3.3 | 1.4 / 3.3 |
| SVTRv2-B (19.8 M) | 99.10 (1,000) | 20.5 / 35.3 | 19.6 / 34.9 | 6.7 / 6.6 | 4.8 / 11.2 | 2.0 / 5.4 | 2.1 / 5.4 |

Accuracy is identical on every backend; float16 changes at most 0.10 % of predictions. The Neural Engine is only used with float16 graphs: in float32 the “CPU + Neural Engine” setting is exactly as fast as “CPU only”, so it appears to fall back to the CPU. Timings are noisy (PyTorch CPU for T ranged from 8.9 to 14.5 ms at 32×128 across runs). Full per-backend tables: `outputs/latency/*.json`.

### Fine-tuned TrOCR

| Dataset | Model | WER (%) | CER (%) |
| --- | --- | ---: | ---: |
| IAM words | TrOCR-large-handwritten | 12.33 | 5.32 |
| SROIE | TrOCR-base-printed | 4.90 | 0.79 |

## Data

| Data | Use | Source |
| --- | --- | --- |
| Union14M-L-Filter (3.22 M crops) | STR training data of the checkpoint | Union14M [2], filtered by [1] |
| IIIT5K [4], SVT [5], IC13 [6], IC15 [7], SVTP [8], CUTE80 [9] | STR test | LMDBs from [OpenOCR-Data](https://huggingface.co/datasets/topdu/OpenOCR-Data) |
| Union14M-Benchmark [2], OST [10], WordArt [11], LTB [12] | STR test | same |
| IAM [13], RIMES [14], NorHand | HTR lines | [Teklia](https://huggingface.co/Teklia) mirrors |
| IAM words, SROIE [15] | TrOCR fine-tuning | Kaggle |
| Romanian synthetic lines | fine-tuning and evaluation | `ocrzoo/generation/generator.py` |

Test labels follow the OpenOCR protocol: whitespace removed, ASCII-folded, at most 25 characters (except LTB), 94-character set. Each dataset keeps its original licence.

## Models

| Model | Type | Weights | Used via |
| --- | --- | --- | --- |
| SVTRv2-T [1] | CNN + attention encoder, CTC head (SMTR [12] guidance decoder used in training) | [OpenOCR](https://github.com/Topdu/OpenOCR) [3] | `ocrzoo.models.openocr_adapter` |
| TrOCR [16] | ViT encoder, autoregressive transformer decoder | Hugging Face `microsoft/trocr-*` | `ocrzoo.cli.training`, `ocrzoo.cli.inference` |
| SVTRv2-S/B [1], SMTR [12], MDiff4STR [19] | CTC, autoregressive and masked-diffusion recognisers | [OpenOCR](https://github.com/Topdu/OpenOCR) [3], Hugging Face `topdu/MDiff4STR` | `ocrzoo.models.openocr_adapter` |
| PARSeq release [20], TrOCR-base-STR [16], OpenOCRv2 [21], EasyOCR, PP-OCR, docTR, PaddleOCR-VL, GOT-OCR2 | pretrained recognisers behind one interface | fetched by the respective package or hub | `ocrzoo.models.zoo.load(name)` |
| Donut [17], Nougat [18] | OCR-free document transformers | Hugging Face | `ocrzoo.models.models` |

Own tools: `ocrzoo.cli.eval_str` (OpenOCR-protocol evaluation on LMDB, parquet and list datasets), `ocrzoo.cli.export_bench` (ONNX / Core ML export with accuracy check and latency per backend), `ocrzoo.metrics.text_metrics` (str36 accuracy, NED, corpus CER/WER).

## References

1. Y. Du et al. *SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition.* ICCV 2025. [arXiv:2411.15858](https://arxiv.org/abs/2411.15858)
2. Q. Jiang et al. *Revisiting Scene Text Recognition: A Data Perspective* (Union14M). ICCV 2023. [arXiv:2307.08723](https://arxiv.org/abs/2307.08723)
3. Topdu/OpenOCR. https://github.com/Topdu/OpenOCR (Apache-2.0)
4. A. Mishra, K. Alahari, C. V. Jawahar. *Scene Text Recognition using Higher Order Language Priors* (IIIT5K). BMVC 2012.
5. K. Wang, B. Babenko, S. Belongie. *End-to-End Scene Text Recognition* (SVT). ICCV 2011.
6. D. Karatzas et al. *ICDAR 2013 Robust Reading Competition.* ICDAR 2013.
7. D. Karatzas et al. *ICDAR 2015 Competition on Robust Reading.* ICDAR 2015.
8. T. Q. Phan et al. *Recognizing Text with Perspective Distortion in Natural Scenes* (SVTP). ICCV 2013.
9. A. Risnumawan et al. *A Robust Arbitrary Text Detection System for Natural Scene Images* (CUTE80). ESWA 2014.
10. Y. Wang et al. *From Two to One: A New Scene Text Recognizer with Visual Language Modeling Network* (OST). ICCV 2021. [arXiv:2108.09661](https://arxiv.org/abs/2108.09661)
11. X. Xie et al. *Toward Understanding WordArt: Corner-Guided Transformer for Scene Text Recognition.* ECCV 2022. [arXiv:2208.00438](https://arxiv.org/abs/2208.00438)
12. Y. Du et al. *Out of Length Text Recognition with Sub-String Matching* (SMTR, LTB). AAAI 2025. [arXiv:2407.12317](https://arxiv.org/abs/2407.12317)
13. U.-V. Marti, H. Bunke. *The IAM-database: an English sentence database for offline handwriting recognition.* IJDAR 2002.
14. E. Grosicki, H. El-Abed. *ICDAR 2011 French Handwriting Recognition Competition* (RIMES). ICDAR 2011.
15. Z. Huang et al. *ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction* (SROIE). ICDAR 2019.
16. M. Li et al. *TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models.* AAAI 2023. [arXiv:2109.10282](https://arxiv.org/abs/2109.10282)
17. G. Kim et al. *OCR-free Document Understanding Transformer* (Donut). ECCV 2022. [arXiv:2111.15664](https://arxiv.org/abs/2111.15664)
18. L. Blecher et al. *Nougat: Neural Optical Understanding for Academic Documents.* 2023. [arXiv:2308.13418](https://arxiv.org/abs/2308.13418)
19. Y. Du et al. *MDiff4STR: Mask Diffusion Model for Scene Text Recognition.* AAAI 2026. [arXiv:2512.01422](https://arxiv.org/abs/2512.01422)
20. D. Bautista, R. Atienza. *Scene Text Recognition with Permuted Autoregressive Sequence Models* (PARSeq). ECCV 2022. [arXiv:2207.06966](https://arxiv.org/abs/2207.06966)
21. X. Ye et al. *OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems.* 2026. [arXiv:2612.19433](https://arxiv.org/abs/2612.19433)
