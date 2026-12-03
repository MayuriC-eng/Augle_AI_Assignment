#!/usr/bin/env bash
# Offline end-to-end demo on SYNTHETIC data (no internet or foundation models needed).
# Requires: pip install -r requirements.txt.  Everything printed is saved to docs/DEMO_RUN.log.
# If LLM_API_KEY is exported, the live-LLM auditor demo runs too (see README for Groq setup).
set -euo pipefail
mkdir -p docs
{
  python make_synthetic_demo.py --out data_synthetic
  python collect_and_annotate.py validate --ann-out data_synthetic/annotations.json --image-dir data_synthetic/images
  python dataset.py --self-test
  pytest -q
  python dataset.py --ann data_synthetic/annotations.json --images data_synthetic/images --preview docs/augmentations_run.jpg
  python train.py --ann data_synthetic/annotations.json --images data_synthetic/images \
      --out-dir outputs_demo --epochs 20 --num-workers 0 --tracker tensorboard
  python llm_auditor.py --ann data_synthetic/annotations.json --metrics outputs_demo/metrics_log.jsonl \
      --backend heuristic --embedder hash --demo --transcript docs/auditor_offline_log.txt
  if [ -n "${LLM_API_KEY:-}" ]; then
    python llm_auditor.py --ann data_synthetic/annotations.json --metrics outputs_demo/metrics_log.jsonl \
        --backend llm --embedder st --demo --transcript docs/auditor_llm_log.txt
  fi
} 2>&1 | tee docs/DEMO_RUN.log
