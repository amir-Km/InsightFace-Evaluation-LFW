# Face Recognition Evaluation using InsightFace

This repository contains the comprehensive evaluation of state-of-the-art Pre-trained Face Recognition models from the `InsightFace` library (`buffalo_s` and `buffalo_l`). The evaluation was conducted across three distinct and challenging datasets.

## 🎯 Project Objectives
1.  **Framework:** Utilize `InsightFace` (ArcFace-based models).
2.  **Architecture:** Implement a Client-Server architecture (using `FastAPI` as the server API to load models into GPU).
3.  **Datasets Evaluated:** 
    *   `LFW` (Standard Labeled Faces in the Wild)
    *   `CA-LFW` (Cross-Age LFW - focus on aging variation)
    *   `CP-LFW` (Cross-Pose LFW - focus on angle/pose variation)
4.  **Metrics:** Calculate Accuracy, False Match Rate (FMR), and False Non-Match Rate (FNMR) based on standard matching protocols.

---

## 🏗️ System Architecture

### Client-Server Implementation (FastAPI)
To prevent continuous reloading of heavy AI models, a robust `FastAPI` server was deployed in a background thread. 
*   **Server:** Loads both lightweight (`buffalo_s`) and heavyweight (`buffalo_l`) models into memory and exposes a `/compare_faces/` POST endpoint.
*   **Client:** Parses the pairs files, maps the corresponding `.jpg` files locally, and sends concurrent requests to the server API, receiving the cosine similarity score.
*   **Threshold:** A cosine similarity threshold of `0.35` was empirically set to strictly separate matches from non-matches, prioritizing 0% False Match Rate for maximum security.

---

## 📊 Evaluation Results & Analysis

The performance of the lightweight model (`buffalo_s`) was compared against the heavy model (`buffalo_l`) across different visual challenges.

### 1. LFW Dataset (Standard Baseline)
| Metric | `buffalo_s` | `buffalo_l` |
| :--- | :--- | :--- |
| **Accuracy** | 94.30% | **96.53%** |
| **FMR (False Match)** | 0.00% | 0.00% |
| **FNMR (False Non-Match)** | 11.41% | 6.93% |
> **Analysis:** Both models achieved a perfect FMR (0.00%), making them highly secure. The larger model significantly reduced the FNMR (by almost half), pushing overall accuracy higher.

### 2. CA-LFW Dataset (Cross-Age Challenge)
*Testing matching capability between young and old photos of the same person.*
| Metric | `buffalo_s` | `buffalo_l` |
| :--- | :--- | :--- |
| **Accuracy** | 92.36% | **95.49%** |
| **FMR (False Match)** | 0.00% | 0.00% |
| **FNMR (False Non-Match)** | 15.27% | 9.01% |
> **Analysis:** Aging poses a difficulty for the lightweight model. Upgrading to `buffalo_l` improved the accuracy by more than 3% by capturing deeper facial bone structures rather than superficial age-related textures.

### 3. CP-LFW Dataset (Cross-Pose Challenge)
*Testing matching capability between frontal and severe profile views.*
| Metric | `buffalo_s` | `buffalo_l` |
| :--- | :--- | :--- |
| **Accuracy** | 87.03% | **93.03%** |
| **FMR (False Match)** | 0.00% | 0.00% |
| **FNMR (False Non-Match)** | 12.97% | 6.97% |
> **Analysis:** Profile poses are the hardest challenge. `buffalo_s` struggled to extract embeddings from extreme side angles. However, `buffalo_l` proved its superiority, bumping the accuracy by a massive **6%** and cutting the error rate significantly.

---

## 💡 Conclusion
The implementation successfully demonstrates that ArcFace-based models maintain an incredible **0.00% False Match Rate** across all challenges under our strict threshold. While `buffalo_s` is excellent for controlled and fast environments, upgrading to `buffalo_l` is highly recommended for enterprise-grade security where aging and bad camera angles are expected.
