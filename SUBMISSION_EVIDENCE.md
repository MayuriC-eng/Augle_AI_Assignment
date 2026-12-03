# Submission evidence

Status is recorded honestly: **Verified** means the check was executed and its output is saved in this repo; **Pending** means it must be run on a machine with internet/GPU/API key and the output committed.

| Requirement (assignment PDF) | Status | Evidence |
|---|---|---|
| 150+ images scraped with Playwright | Pending | `data/images/`, `data/images/sources.json`, `outputs/run_log.txt` |
| Zero-shot labels (Grounding DINO / SAM) in COCO JSON | Pending | `data/annotations/instances.json`, `outputs/annotation_previews/` |
| COCO schema validation | Verified on synthetic data; pending on real data | `docs/DEMO_RUN.log`, `outputs/run_log.txt` |
| OpenCV resize / normalise / affine with box and mask consistency | Verified | `python dataset.py --self-test`; `pytest -q`; `docs/augmentations_synthetic.jpg` |
| Custom Dataset/DataLoader reading COCO | Verified (dataset class); DataLoader run pending | `tests/test_geometry.py::test_dataset_reads_coco` |
| Custom CNN, manual loop, custom loss, LR scheduler, early stopping | Code written; run pending | `train.py`, `outputs/metrics_log.jsonl`, `outputs/training_summary.json` |
| W&B / TensorBoard curves and augmented sample images each epoch | Pending | `outputs/tensorboard/` (screenshot recommended) |
| RAG auditor: ingestion, embeddings, vector store, retrieval | Verified offline (hash embedder, synthetic data); semantic run pending | `docs/auditor_demo_synthetic.txt` |
| Tool calling, at least two distinct scenarios | Routing verified with the offline heuristic (not an LLM); live LLM run pending | `docs/auditor_demo_synthetic.txt`, `outputs/auditor_demo_log.txt` |
| `requirements.txt` with exact pins | Written; clean install to be confirmed | `requirements.txt` |
| README with setup, architecture, sample outputs | Done; real-data demo section to be filled | `README.md` |
| Private GitHub repository shared with reviewer | Pending | repo settings |

## How to produce the pending evidence
Open `run_on_colab.ipynb` in Google Colab (GPU), upload the repo zip, Run all, then unzip the downloaded `results.zip` into this folder and commit. Take screenshots of TensorBoard (loss curves and image tab) and save them under `outputs/`.

## What not to claim
- Do not state that the heuristic auditor is an LLM.
- The `mAP50` reported by `train.py` is a custom IoU 0.5 metric, not official COCO AP.
- A detector trained from scratch on ~150 pseudo-labelled images is a pipeline demonstration, not a production model.
