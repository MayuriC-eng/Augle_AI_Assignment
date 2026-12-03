# License and provenance review

This file records what must be checked before the dataset or code is shared beyond the assessment.

## Images
- Images are downloaded from Wikimedia Commons search results. **Licences differ per file** (public domain, CC BY, CC BY-SA, ...). The scraper records each image's source page in `data/images/sources.json` but does **not** capture author or licence fields.
- Before redistributing the images or a trained model's training data: open each source page, record author, licence and attribution requirements, and remove files whose terms you cannot meet.
- Set a real contact address with `--contact`; the scraper sends it in its User-Agent, as Wikimedia asks of automated clients. Keep the built-in delay and do not raise the request rate.

## Models and libraries (verify on each model card / package page)
| Component | Used for | Note |
|---|---|---|
| `IDEA-Research/grounding-dino-tiny` | zero-shot boxes | check the licence shown on its Hugging Face model card |
| `facebook/sam-vit-base` | masks | check the licence on its model card |
| `sentence-transformers/all-MiniLM-L6-v2` | embeddings | check the licence on its model card |
| PyTorch, torchvision, OpenCV, FAISS, Playwright, etc. | pipeline | see each package's licence on PyPI |

## LLM provider
- Using a hosted LLM sends dataset statistics and retrieved chunk text (file names, box sizes) to the provider. No images are sent. Check the provider's terms. Never commit API keys; use environment variables.

## This repository's code
- No licence file is included. Add one of your choice if you publish the code.
