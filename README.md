# KRAKEN-VLM: An Efficient Vision-Language Model with Task-Routed Mixture of Decoders

**KRAKEN-VLM** is a resource-efficient multi-task Vision-Language Model (VLM) based on a task-adaptive Mixture of Decoders (MoD) architecture.

The model employs six specialized decoders and a trainable router that dynamically selects the appropriate decoder for each input, allowing multiple vision-language tasks to share a common multimodal representation while maintaining task-specific processing.

This repository contains the implementation of the architecture, training pipeline, evaluation utilities, and inference code presented in the published paper.

## Architecture

KRAKEN-VLM consists of three main components:

- **Vision Encoder:** CLIP-based visual feature extraction.
- **Vision-Language Fusion Module (VLFM):** Combines visual and textual representations.
- **Mixture of Decoders (MoD):** Six task-specific decoders controlled by a trainable routing network.

### Supported Tasks

The architecture includes specialized decoders for:

1. Visual Question Answering (VQA)
2. Image Classification
3. Object Counting
4. Attribute Recognition
5. Relationship Reasoning
6. Image Captioning

The router dynamically selects a decoder based on the multimodal input.



## Repository Structure

```text
Kraken-vlm/
│
├── model/
│   └── Model architecture components
│
├── config.py
│   └── Central configuration, pretrained model identifiers,
│       and checkpoint filenames.
│
├── dataset.py
│   └── Dataset loading, image/text preprocessing,
│       and multi-task batch scheduling.
│
├── train_stage1.py
│   └── Stage 1: Q-Former training.
│
├── train_stage2.py
│   └── Stage 2: Vision-Language Fusion Module training.
│
├── train_stage3.py
│   └── Stage 3: Mixture of Decoders training.
│
├── train_router.py
│   └── Router training and routing evaluation.
│
├── evaluate.py
│   └── Model evaluation utilities.
│
├── inference.py
│   └── Image-based inference and text generation.
│
├── requirements.txt
│   └── Python dependencies.
│
└── .gitignore
    └── Excludes datasets, checkpoints, and temporary files.
```

## Training Pipeline

Training is organized into three main stages:

**Stage 1 – Q-Former Training**

Learns visual-language alignment through image-text contrastive, matching, and generation objectives.

```bash
python train_stage1.py
```

**Stage 2 – Vision-Language Fusion**

Trains the multimodal fusion module using multiple task-specific datasets.

```bash
python train_stage2.py
```

**Stage 3 – Mixture of Decoders**

Trains the task-specific decoder architecture using multi-task learning.

```bash
python train_stage3.py
```

**Router Training**

Trains the routing network to select the appropriate decoder for each task.

```bash
python train_router.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/layadi-abderaouf/Kraken-vlm.git
cd Kraken-vlm
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The project uses PyTorch, Hugging Face Transformers, Pillow, and other supporting libraries.

## Datasets and Configuration

The model uses multiple datasets for its different training tasks, including:

- Visual Genome
- MS COCO
- Flickr30k
- VQAv2
- TallyQA
- EXODUS

Dataset annotations are processed in JSONL format. Each sample includes fields such as:

- `image`: Image filename.
- `prompt`: Text input or question.
- `target`: Target response.
- `task`: Associated task identifier.
- `targets`: Optional list of alternative ground-truth answers.

Configure dataset paths and checkpoint settings in `config.py` and the corresponding training scripts before running the experiments.

Pretrained components are loaded through Hugging Face model identifiers. Trained checkpoints are saved locally and are not included in this repository.

## Inference

The `inference.py` script provides image-based inference using the trained KRAKEN-VLM model.

It supports autoregressive text generation and beam search.

Before running inference, ensure that the required trained checkpoints are available in the project directory.

```bash
python inference.py
```

## Published Paper

This implementation accompanies the following research article:

**KRAKEN-VLM: An Efficient Vision-Language Model with Task-Routed Mixture of Decoders**

**Author:** Abderaouf Layadi

**Journal:** Innovative Artificial Intelligence

**Volume:** 2, Issue: 2, Pages: 56–66, 2026.

**Publication Date:** November 30, 2026.

- [Read the published paper](https://dergipark.org.tr/en/pub/innai/article/2070985)
- [Download the paper (PDF)](https://dergipark.org.tr/en/pub/innai/article/2070985)
- [Source code (GitHub)](https://github.com/layadi-abderaouf/Kraken-vlm)

### Citation

If you use this work in your research, please cite:

```bibtex
@article{layadi2026krakenvlm,
  author  = {Layadi, Abderaouf},
  title   = {KRAKEN-VLM: An Efficient Vision-Language Model
             with Task-Routed Mixture of Decoders},
  journal = {Innovative Artificial Intelligence},
  volume  = {2},
  number  = {2},
  pages   = {56--66},
  year    = {2026}
}
```

## Author

**Abderaouf Layadi**

Research interests: Artificial Intelligence, Computer Vision, Vision-Language Models, and Multimodal Learning.

- GitHub: [@layadi-abderaouf](https://github.com/layadi-abderaouf)

---

If you find this work useful, consider starring the repository.
