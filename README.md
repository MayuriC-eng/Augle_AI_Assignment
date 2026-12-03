# Augle AI Intern Assignment

**Track:** AI / ML Engineering · **Project:** Automated Curation, Vision Training & LLM Data Auditing  
**Subject:** industrial robotic arms (classes `robot_arm`, `gripper`, `robot_base`)

Pipeline: Playwright scrape → Grounding DINO + SAM zero-shot labels → COCO JSON → from-scratch CNN detector (PyTorch) → RAG auditor with Python tool calling.

> **Execution status (3 Dec 2026):** the Colab run reached model-weight downloads and the geometry self-test, and the test suite passed (34 tests). However, the real-data pipeline did **not** complete: the scraper stopped because Playwright was unavailable; the COCO file contained 0 images and 0 annotations; training and the auditor then failed because the dataset was empty. No trained checkpoint, meaningful training metrics, or successful live-LLM audit is evidenced by the supplied logs. See Section 8 for the exact results.

## 1. Repository layout

```
├── collect_and_annotate.py   Phase 1: scrape, auto-label, COCO validation
├── dataset.py                Phase 1/2: OpenCV geometry pipeline, COCO Dataset, self-test, preview
├── train.py                  Phase 2: custom CNN, loss, manual loop, scheduler, early stopping, tracking
├── llm_auditor.py            Phase 3: chunk, embed, FAISS, grounded LLM with tools
├── preview_annotations.py    overlays labels on images for manual QA
├── requirements.txt          exact pins
├── README.md · SUBMISSION_EVIDENCE.md · LICENSE_REVIEW.md
├── make_synthetic_demo.py · run_demo.sh · run_on_colab.ipynb · tests/ · docs/
├── data/
│   ├── images/               downloaded images + sources.json (provenance)
│   └── annotations/instances.json   COCO annotations
└── outputs/                  best.pt, metrics_log.jsonl, training_summary.json, tensorboard/, auditor logs
```

## 2. Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
pytest -q
```
For a CUDA machine install the PyTorch/torchvision wheel pair matching your CUDA version and update the two pins. Confirm the pins resolve in a clean environment before submitting.

**LLM key (Phase 3 live mode).** Any OpenAI-compatible tool-calling endpoint works. Free option: create a key at <https://console.groq.com/keys>, then
```bash
export LLM_API_KEY=gsk_...
export LLM_BASE_URL=https://api.groq.com/openai/v1
export LLM_MODEL=llama-3.3-70b-versatile
```
Free tiers and model names change; pick another tool-calling model if this one is retired. Never commit keys.

## 3. Phase 1: collection, annotation, COCO

```bash
python collect_and_annotate.py scrape   --image-dir data/images --target 170 --min-side 600 --width 1600 --contact you@mail.com
python collect_and_annotate.py annotate --image-dir data/images --ann-out data/annotations/instances.json
python collect_and_annotate.py validate --image-dir data/images --ann-out data/annotations/instances.json
python preview_annotations.py --n 40          # inspect overlays in outputs/annotation_previews/
```
* **Scraper:** Playwright drives Chromium over Wikimedia Commons search (10 robot-arm queries, paginated), downloads images through the browser context, keeps those with short side ≥ 600 px, de-duplicates by SHA-1, and records provenance in `data/images/sources.json`. It warns if fewer than the target are collected.
* **Auto-labelling:** one Grounding DINO pass per category (the class comes from the prompt), per-class NMS, then SAM masks from each box → COCO polygons. `bbox` is the tight box of the polygon and `area` the mask pixel count, so box and mask agree. Use `--no-sam` for boxes only; `--categories name ...` or `--category name="prompt."` to change classes.
* **Validation gate:** unique ids, valid references, `[x,y,w,h]` format, positive sizes, boxes inside the image, polygons ≥ 3 points inside their box, `area > 0`; `pycocotools` is also used if installed. `annotate` exits non-zero on failure.
* **Pseudo-labels are not ground truth.** Review the overlays, fix prompts/thresholds (`--box-threshold`, `--text-threshold`) and regenerate if needed.

## 4. Phase 2: preprocessing and training

```bash
python dataset.py --self-test
python dataset.py --preview outputs/augmentation_preview.png
python train.py --tracker tensorboard            # or --tracker wandb
python train.py --epochs 2 --batch-size 2 --max-samples 8 --num-workers 0 --tracker none --out-dir outputs_smoke   # smoke test
tensorboard --logdir outputs/tensorboard
```
**Preprocessing (`dataset.py`).** Letterbox resize, horizontal flip, random affine (rotation, scale, shear, translation), brightness/contrast jitter, then normalisation. Objects are polygons in continuous coordinates; each transform is a 3×3 matrix applied once to the pixels and exactly to the vertices; masks are rasterised and boxes derived from the transformed polygons (clipped objects use the tight box of their visible mask; objects < 25 % visible are dropped). `cv2.warpAffine` uses pixel-centre coordinates, so matrices are conjugated by a half-pixel shift. `--self-test` and `tests/test_geometry.py` check mask/box agreement with the warped pixels over random draws. Augmentations are seeded per `(seed, epoch, index)`, so results do not depend on the number of workers.

**Task and model.** Anchor-free detection (CenterNet style: centre heatmap + size + sub-pixel offset at stride 4). `CenterNetLite` has about 6–7 M parameters, no pretrained weights:

| Part | Choice | Reason |
|---|---|---|
| Stem | 5×5 conv stride 2, then 3×3 | larger first kernel for edges/texture of thin metal links; early downsampling saves memory |
| Stages | 2‑2‑3‑2 residual blocks, widths 64/128/256/256, strides 4→32 | ~150 images cannot support a deep net; ~9 blocks give whole-arm receptive field with limited overfitting |
| Kernels | 3×3 in blocks | two stacked 3×3 = 5×5 receptive field with fewer weights |
| Skips | identity, 1×1 strided projection on shape change | healthy gradients through BatchNorm–SiLU stacks; blocks written from scratch (no torchvision ResNet) |
| Neck | FPN-lite top-down to stride 4 | grippers are small; stride 4 keeps them resolvable |
| Heads | 3×3→1×1 per head, heatmap bias −2.19 | prior p≈0.1 stabilises early focal-loss training |

**Loss and loop.** Penalty-reduced focal loss on the Gaussian heatmap + masked L1 for size (×0.1) and offset (×1), in fp32. Manual loop: `zero_grad` → autocast forward (CUDA only) → loss → `GradScaler` backward → `unscale_` → gradient clipping → step → **OneCycleLR** per iteration. Tensors are moved with `.to(device, non_blocking=True)`. Early stopping on validation loss (`--patience`, `--min-delta`); `best.pt`/`last.pt` saved each epoch; `training_summary.json` written at the end.

**Metric.** `mAP50` is a custom all-point AP at IoU 0.5, **not** official COCO AP@[.5:.95]. For formal reporting use `pycocotools` evaluation.

**Tracking.** TensorBoard or W&B: loss, LR and mAP curves plus, every epoch, a grid of freshly augmented training images with GT boxes and a grid of validation predictions (red) over GT (green). `outputs/metrics_log.jsonl` is what the auditor reads.

## 5. Phase 3: RAG data auditor

```bash
python llm_auditor.py --backend heuristic --embedder hash --demo     # offline, no key (NOT an LLM)
python llm_auditor.py --backend llm --embedder st --demo             # live LLM + semantic embeddings
python llm_auditor.py --backend llm --embedder st --query "Is my dataset class-imbalanced?"
python llm_auditor.py --tools-only                                   # raw tool outputs
```
* **Ingestion:** COCO → summary chunk, class-balance chunk, one chunk per category, windows of 8 images with boxes; `metrics_log.jsonl` → training-summary chunk plus 5-epoch windows.
* **Retrieval:** `all-MiniLM-L6-v2` embeddings (or the offline hashing embedder), L2-normalised, FAISS `IndexFlatIP` (NumPy fallback). Retrieved chunk ids are injected into the prompt and must be cited.
* **Tools (plain Python over the JSON):** `find_suspicious_small_boxes`, `class_distribution`, `bbox_area_statistics`, `check_annotation_integrity`. Errors go back to the model as JSON; the loop is capped at 4 tool rounds.
* **Demo:** five questions: overview (RAG), small boxes, class imbalance and integrity (three distinct tool scenarios), overfitting (RAG over the metrics log). Transcript saved to `outputs/auditor_demo_log.txt`.
* The heuristic backend only routes keywords to tools. It exists to test the plumbing offline and must not be presented as LLM tool calling.

## 6. End-to-end run order

```bash
python collect_and_annotate.py scrape --contact you@mail.com
python collect_and_annotate.py annotate
python collect_and_annotate.py validate
python preview_annotations.py
python dataset.py --self-test && python dataset.py --preview outputs/augmentation_preview.png
python train.py --tracker tensorboard
python llm_auditor.py --backend heuristic --embedder hash --demo
python llm_auditor.py --backend llm --embedder st --demo
```
Or open `run_on_colab.ipynb` in Colab (GPU) and Run all. `./run_demo.sh` runs a fast offline version on synthetic data.

## 7. Acceptance checklist and limitations
See `SUBMISSION_EVIDENCE.md` for the requirement-by-requirement checklist and `LICENSE_REVIEW.md` for licensing. Limitations: pseudo-label quality needs human review; a from-scratch detector on ~150 images will have low mAP; Wikimedia results change over time, so the committed manifest and COCO file are the reproducible artefacts; library pins need a clean-install check.

## 8. Execution report (Google Colab, 3 December 2026)

This section records the results in the supplied `outputs/run_log.txt` and `config.json`. It is an execution report, **not a successful end-to-end demo**. The log contains failed pipeline attempts; the failures are reported transparently below.

### 8.1 Runtime configuration

The supplied `config.json` records these training settings:

| Setting | Value |
|---|---:|
| Image size | 384 |
| Batch size | 16 |
| Maximum samples | 0 (no explicit cap) |
| Epochs | 100 |
| Learning rate | 0.002 |
| Weight decay | 0.0001 |
| Validation fraction | 0.20 |
| Early-stopping patience | 15 |
| Minimum improvement | 0.001 |
| Gradient clipping | 5.0 |
| Model width | 32 |
| Data-loader workers | 2 |
| Random seed | 42 |
| Automatic mixed precision | Enabled |
| Tracker | TensorBoard |
| Visualisations per epoch | 8 |

The run log reports `device=cuda` when the training script started, so the training attempt selected CUDA.

### 8.2 Steps that completed

- Grounding DINO Tiny weights downloaded and loaded (978/978 weight entries).
- SAM ViT-Base weights downloaded and loaded (314/314 weight entries).
- The COCO validator executed, but reported **0 images, 0 annotations, and 3 categories**. A validator accepting an empty COCO structure does not mean a usable dataset was created.
- The geometry self-test passed: `20 random affine draws: mask IoU > 0.9, box error < 3 px`.
- The Python test suite passed: **34 passed in 2.15s**.

### 8.3 Errors and incomplete stages

**Image collection — not completed**

The scraper failed while importing Playwright:

```text
ModuleNotFoundError: No module named 'playwright'
```

The supplied log does not show successful image collection. The annotation file subsequently remained empty.

**COCO dataset**

```text
COCO validation passed: 0 images, 0 annotations, 3 categories
```

This is an empty dataset, not a successful real-data annotation result.

**Model training — not completed**

Training started with `train=0 val=0` and `device=cuda`, then stopped because the training dataset had no samples:

```text
ValueError: num_samples should be a positive integer value, but got num_samples=0
```

No completed training run, validation score, mAP50, `best.pt`, or `training_summary.json` is demonstrated by the supplied log.

**LLM auditor — not completed**

The auditor stopped while summarising the empty COCO annotations:

```text
ValueError: max() iterable argument is empty
```

The supplied log therefore does not demonstrate a successful RAG response or live LLM tool-calling session.

### 8.4 Overall result

| Component | Evidence-based status |
|---|---|
| Model-weight downloads | Completed |
| COCO validation command | Executed; dataset empty |
| Geometry self-test | Passed |
| Automated test suite | 34 passed |
| Playwright scraping | Failed — dependency missing |
| Grounding DINO + SAM annotation of collected images | Not demonstrated |
| CNN training | Failed — zero training samples |
| Training metrics/checkpoint | Not generated in the supplied evidence |
| LLM auditor | Failed — empty annotation set |
| Successful end-to-end real-data run | Not completed |

### 8.5 How to resume the pipeline

Install Playwright and its Chromium browser in the Colab runtime before rerunning collection:

```bash
pip install playwright
playwright install chromium
```

Then rerun the scraper, confirm that `data/images/` contains downloaded images, run annotation and validation, and verify that `data/annotations/instances.json` reports non-zero image and annotation counts. Only after that should training and the auditor be rerun.

Do not report training accuracy, mAP, model checkpoint availability, or successful LLM answers unless a later run produces those outputs. Replace this section with updated evidence if a successful run is completed.

---

## 9. Reproducibility and submission notes

- Keep `config.json` and the execution log with the submission so the reported settings and outcomes can be checked.
- Do not commit API keys, access tokens, or other credentials.
- The supplied run evidence is incomplete. The 34 passing tests and geometry self-test are valid test results, but they do not establish that scraping, annotation, training, or live LLM auditing completed successfully.
- Review `SUBMISSION_EVIDENCE.md` for the requirement checklist and `LICENSE_REVIEW.md` for licensing notes.
