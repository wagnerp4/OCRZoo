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

## Results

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
| Donut [17], Nougat [18] | OCR-free document transformers | Hugging Face | `ocrzoo.models.models` |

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
