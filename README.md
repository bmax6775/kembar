# Kembar: your pet has a twin in a shelter

![Kembar](media/cover.jpg)

A visitor shows a photo of their own cat or dog. The page finds the shelter animal that looks most like it, and the visitor buys their pet's twin a meal. The AI runs in the visitor's browser: no photo is uploaded, and there is no server to pay for. Made for the Kaggle contest "PetFinder.my AI Fur Good".

**Not proven yet:** nobody has donated through Kembar. The checkout in the demo is simulated; the demo animals are real CC0 photos with invented names, stories and needs.

**Try it now:** https://bmax6775.github.io/kembar/app/

## Use it

| I want to | Do this |
|---|---|
| see it on my computer | `python3 -m http.server 8765 --directory app`, then open http://localhost:8765 |
| put it online | copy the folder `app/` to any static host. No build step, no keys. On GitHub Pages the address ends in `/app/` |
| make a page for my shelter | open `app/shelter.html`, add photos, download the finished folder |
| show it inside my own site | one line, see `app/embed-demo.html` |
| train the model again | run `notebook/kembar.ipynb` (it downloads its data; use a GPU), copy `kembar.onnx.gz` and `meta.json` from `kembar_out/` to `app/model/`, raise the number in `app/sw.js`, and compute the demo animals again with `tools/make_demo_shelter.py` |

## What was measured

The task: find another photo of the same animal, when both photos are moved to new places with new light. 485 test animals, 201 photographers who appear nowhere in training.

| Right animal first | |
|---|---|
| Coat colour alone, with a perfect cut-out | 6.2% |
| MobileNetV3 as published | 14.7% |
| DINOv2-small as published | 30.7% |
| **Kembar, 2.9 MB** (95% interval 33.3 to 40.1%) | **36.7%** |

Weak points: the test result is lower than validation (44.7%); on breeds never seen in training it finds fewer neighbours of the same breed (86%) than the published network (91%); the test photos were used twice; no people were asked whether the twins convince them. Everything is in `notebook/kembar.ipynb`, all numbers in `notebook/results.json`, the limits in section 10 of the notebook.

## What is in here

- `app/`: the page for visitors, the page for shelters, the model (`app/model/`), the demo animals
- `notebook/`: training and tests, with outputs; `data/photos.csv` credits every photo
- `tools/`: how the photo list, the demo, the pictures and the video were made. They expect a working folder `.cache/` and are here for transparency, not as a product
- `media/`: cover, screenshots, video

## Licences

Code and model weights: Apache 2.0 (`LICENSE`). Text, screenshots and video: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Demo photos: CC0. Data and other people's work: `CREDITS.md`, `licences/`. AI assistance: Claude (Anthropic) wrote the code, the notebook and the text under the author's direction.
