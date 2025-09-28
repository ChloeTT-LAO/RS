# [NON-Stable] Overview

> [!WARNING]  
> This document is mainly derived from [@https://chatgpt.com/share/68b28d32-3ad4-8000-9f30-0283e0a62afd](https://chatgpt.com/share/68b28d32-3ad4-8000-9f30-0283e0a62afd) which was supervised by sakura and may contain big mistakes, only used for a quick start. The exact project content might be greatly different. Please follow keynote as standard.

> **Scope:** This document restructures our prior report into an **Introduction → Related Work → Proposed Method** layout, focused on our approach. **Evaluation** is intentionally left **TBD** for a companion doc.

---

## 1) Introduction

- **Problem:** First responders require fine-grained, building-level situational awareness from remote sensing data during disasters. However, clean post-event optical imagery is often unavailable due to clouds, smoke, or darkness, while SAR provides reliable all-weather coverage but is harder to interpret.

- **Gap:** Existing Vision-Language Models (VLMs) lack the specialized knowledge for remote sensing, particularly in understanding SAR imagery and performing temporal reasoning between pre-event and post-event data. Aligning different modalities like Optical and SAR is challenging due to their physical and appearance differences.

- **Opportunity:**
    - The **BRIGHT** dataset provides pre-event optical and post-event SAR imagery with high-resolution labels for building-level damage, which is ideal for training a practical, all-weather model [Chen et al., 2025].
    - **DOFA-CLIP** offers a language-aligned Earth Observation foundation model that supports multiple modalities, including SAR and optical, making it a suitable backbone for a single encoder [Xiong et al., 2025].
    - Recent Remote Sensing VLMs (e.g., GeoChat) and temporal EO assistants (e.g., TEOChat) have demonstrated that instruction-tuned MLLMs can converse about RS imagery, but they are typically limited to a single modality or a single point in time [Kuckreja et al., 2024; Irvin et al., 2024].

- **Goal:** To build a temporal, cross-modality VLM that processes pre-event optical and post-event SAR imagery along with a user prompt to generate accurate, grounded, and natural language outputs for disaster response.

---

## 2) Related Work (condensed)

- **Remote-sensing VLMs & benchmarks:**
    - **GeoChat:** Adapts LLaVA for grounded RS dialogue [Kuckreja et al., 2024].
    - **EarthVQA:** Introduces RS-VQA with relational reasoning [Wang et al., 2024].
    - **VRSBench:** Provides large-scale captions/QA/grounding for RS VLMs [Li et al., 2024].
    - **XLRS-Bench:** Focuses on ultra-high-resolution MLLM understanding [Wang et al., 2025].

- **Cross-modality (Optical↔SAR) pretraining:**
    - **CROMA:** Aligns SAR/optical with contrastive + masked objectives [Fuller et al., 2023].
    - **DeCUR:** Decouples common vs unique modality representations for SAR/optical [Wang et al., 2024].

- **EO/Foundation models:**
    - **SatlasPretrain:** Curates large RS pretraining data [Bastani et al., 2023].
    - **SpectralGPT:** Explores spectral/token-level EO foundation modeling [Hong et al., 2024].
    - General VLM backbones like **Qwen-VL** and **InternVL** provide strong LVLM scaffolds [Bai et al., 2023; Chen et al., 2023].

- **Language-aligned vision pretraining:**
    - **CLIP** and **SigLIP:** Demonstrate scalable image-text alignment; SigLIP's loss simplifies pairwise training and scales well [Radford et al., 2021; Zhai et al., 2023].

- **Change detection / temporal modeling:**
    - Image-only temporal models (e.g., **ChangeMamba**) capture spatio-temporal dynamics but lack semantic, conversational outputs [Chen et al., 2024].
    - **xBD:** Popularized building-damage assessment from optical imagery [Gupta et al., 2019].

---

## 3) Proposed Method: **BRIGHT-VLA** (working name)

### 3.1 Input & Task

- **Inputs:**
  - **I⁽pre,opt⁾:** pre-event optical tile(s) (VHR)
  - **I⁽post,SAR⁾:** post-event SAR tile(s) (VHR)
  - **q:** user prompt (e.g., "Which blocks are severely damaged near the hospital?")
- **Output:** Natural-language response with optional structured tokens (geo-refs, lists, severity tags).

### 3.2 Architecture (projection-based VLM)

We adopt a **projection-style** VLM: **Visual Encoder → Projection (to LLM tokens) → Frozen LLM** (e.g., Qwen-VL/InternVL style), specialized for RS cross-modality and temporal cues [Bai et al., 2023; Chen et al., 2023].

- **(A) Visual Encoder(s): DOFA-CLIP**
    - Use **DOFA-CLIP** as the **single** encoder for both optical and SAR modalities, leveraging its language-aligned EO representation [Xiong et al., 2025].
    - **Options for instantiation:**
        1. **Weight-shared dual branches:** A copy of DOFA-CLIP with shared weights for both optical and SAR.
        2. **Weight-untied dual branches:** Initialize both branches from DOFA-CLIP but fine-tune them separately for each modality.
    - **Rationale:** This approach maintains a common representational language-space while allowing for modality-specific adaptations.

- **(B) Projection Layer(s):**
    - **Options:**
        - A **shared** MLP projector for both optical and SAR.
        - **Separate** MLPs for each modality to handle different statistics.
    - We will compare both, with the default being **separate** projectors for better stability initially.

- **(C) Temporal & Cross-Modality Fusion:**
    - Given encoded representations {z⁽pre,opt⁾, z⁽post,SAR⁾}:
        - **Fusion tokenization:** Concatenate modality-aware visual tokens with learnable markers like **\[PRE]**, **\[POST]**, **\[OPT]**, and **\[SAR]**, and interleave them with position/geo tags.
        - **Temporal aggregator:** A lightweight **Cross-Modal Temporal Adapter** using a few cross-attention blocks to compare pre- and post-event cues, inspired by temporal SSL and change-detection designs [Chen et al., 2024]. The output is a set of fused tokens that are passed to the projector and then the LLM.

- **(D) LLM:**
    - Freeze a capable, instruction-tuned **multilingual LVLM** backbone (e.g., **Qwen-VL** / **InternVL**) to preserve general world knowledge and reliable dialogue capabilities. Only the adapters and visual-side modules will be trained [Bai et al., 2023; Chen et al., 2023].

### 3.3 Training Data & Curriculum

- **Primary supervised source:** The **BRIGHT** dataset, which is globally distributed, has VHR, and provides **Optical(pre)** + **SAR(post)** imagery with building-level damage labels across many disaster types [Chen et al., 2025]. This perfectly matches our operational setting.

---

## 5) Project Status & Roadmap

- **Design frozen:** As detailed in this document.
- **Data pipelines ready:** Primarily using BRIGHT, with auxiliary datasets being optional.
- **Evaluation TBD:** A separate `evaluation.md` will define metrics, protocols, and ablations, including:
    - Modality projector sharing
    - Encoder sharing
    - Temporal adapter variants
    - Data mix ratios
    - Robustness on unseen disasters and occlusions (e.g., clouds, smoke)
