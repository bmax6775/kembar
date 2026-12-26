# Credits: data, models and software (checked 2026-12-26)

The contest allows only data and models whose licence permits commercial use (host FAQ). No PetFinder.my data is used, and its site was never queried.

| What | Used for | Licence | Source |
|---|---|---|---|
| 2,728 photos of 1,364 cats and dogs, 608 outdoor photos | training, validation, test | CC0 or CC BY, chosen photo by photo | iNaturalist; credit of every photo in `notebook/data/photos.csv` |
| Oxford-IIIT Pet Dataset, 7,349 photos, 37 breeds | training, test on 12 unseen breeds | CC BY-SA 4.0 (dataset page) | https://www.robots.ox.ac.uk/~vgg/data/pets/ |
| Caltech-101 | "not a pet" examples; one cup photo is shown in the video, credited on screen | CC BY 4.0 | https://data.caltech.edu/records/mzrjq-6wc02 |
| MobileNetV3-large weights (`ra_in1k`) | starting point of our model | Apache 2.0 (timm model card) | https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k |
| DINOv2-small weights | teacher during training, and comparison; not shipped | Apache 2.0 | https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m |
| DeepLabV3-ResNet50 (torchvision) | cutting pets out for training and test | BSD 3-clause | https://pytorch.org/vision |
| 70 photos in the demo page | demo shelter and sample pets | CC0 | iNaturalist; photo numbers in `app/demo/shelter.json` |
| Photos in the screenshots and the rest of the video | page, twins, hidden-animal slide | CC0 | iNaturalist |
| ONNX Runtime Web 1.31.1 | runs the model in the browser | MIT | npm |
| Kokoro 82M voice model (`af_heart`) | the synthetic voice in the video; not shipped | Apache 2.0 | https://huggingface.co/hexgrad/Kokoro-82M |
| Bricolage Grotesque | the page's typeface | SIL OFL 1.1 | npm, fontsource |

**To know:**
- The names, stories and needs of the demo animals are **invented**. The photos are real.
- The demo photos were chosen by eye. The licence and "not a dead animal" come from iNaturalist's own fields.
- ImageNet, on which the starting weights were trained, has its own terms for the *images*. We rely on the licence of the published weights, as the host asks. A judge could see this more strictly.
- Oxford's CC BY-SA covers the photos. We pass on none of them, only weights learned with them.
