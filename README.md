# Automatic Sorting Trash Bin

An automatic sorting trash bin that uses a computer vision model to work out what kind of garbage an item is, then sorts it into the proper bin: recycling, compost or landfill.

Mixed-up bins are a big reason recycling fails: one wrong item can contaminate a whole load. So this bin follows one rule: **if the model isn't confident, the item goes to landfill.** It never guesses into recycling.

> **Status:** early prototype. The vision demo works with a webcam today. The tilting sorting plate (servos) is next.

## How it works

1. A camera looks at the item on the sorting plate.
2. A small image classifier running on a Raspberry Pi 5 predicts the material.
3. The material maps to a bin. Anything below the confidence threshold goes to landfill.
4. *(Coming soon)* Servos tilt a 3D-printed plate to drop the item into that bin.

## Hardware

| Part | Notes |
| --- | --- |
| Raspberry Pi 5 (8 GB used here; 4 GB should work) | 64-bit Raspberry Pi OS with desktop |
| USB webcam | any UVC webcam |
| 3 × Studica 75002 servos + PCA9685 driver + 6 V supply (≥ 6 A) | tilting sorting plate |

## Quick start (vision demo)

```bash
git clone https://github.com/zaina1405/Automatic-Sorting-trash-bin.git
cd Automatic-Sorting-trash-bin
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
python vision/webcam_demo.py
```

The first run downloads the model weights from Hugging Face. Run it from the Pi's desktop (or Raspberry Pi Connect screen sharing), because it opens a preview window.

Options: `--camera 1` for a different webcam, `--threshold 0.8` to be stricter, `--every 1` to classify every frame.

### Detector with bounding boxes (no training)

```bash
python vision/detect_demo.py
```

This uses [YOLOE](https://docs.ultralytics.com/models/yoloe/), an open-vocabulary detector. Instead of a fixed set of classes, you list item descriptions per bin in the `ITEMS` dictionary at the top of the script (for example `"banana peel"` under compost), and it draws a box around each one it finds. The most confident box decides the bin, and anything below `--threshold` goes to landfill. Use `--model yoloe-26n-seg.pt` for a faster, smaller model.

### Sort with your own trained model and collect data

```bash
python vision/sort_demo.py --model best.pt
```

Runs a YOLO detector you trained yourself. Press SPACE to sort the current item, then answer in the terminal whether the bin was right; if not, pick the real class. Each answer saves the photo with a YOLO-format label to `collected/`, ready to add to the next training run, and logs the decision to `collected/decisions.csv` so you can measure real-world accuracy. Use `--no-feedback` to just sort, and `--auto` to run hands-free. Auto mode needs no extra sensor: it photographs the empty plate at startup, then uses background subtraction to notice when any item lands and stops moving, even one the model can't name (that goes to landfill). Press `r` to retake the empty-plate photo if the lighting changes.

Add `--servo` to tilt the plate into the chosen bin. Without it, the plate's moves are only printed.

### Retraining with photos from the bin

Photos saved by `sort_demo.py` (in `collected/`) can be added to the next training run on a GPU PC:

```bash
python training/retrain.py --dataset path/to/data --collected path/to/collected --weights path/to/best.pt
```

It holds out the newest 20% of your photos for validation, repeats your own photos in training so they aren't drowned out by the open dataset, adds new classes such as LANDFILL, and fine-tunes from your current model.

Other datasets can be added with `--extra-dataset` (repeatable). They first need their class ids rewritten to match yours, and unwanted classes dropped:

```bash
python training/remap_dataset.py --base path/to/data --extra path/to/tissues --map "Tissues=BIODEGRADABLE"
python training/retrain.py --dataset path/to/data --extra-dataset path/to/tissues_remapped --weights best.pt
```

For everyday objects that trash datasets skip (pens, forks, cans), `training/fetch_openimages.py` downloads boxed photos from [Open Images](https://storage.googleapis.com/openimages/web/index.html) in the same layout:

```bash
python training/fetch_openimages.py --out path/to/openimages --classes Pen Fork Spoon "Tin can" "Plastic bag"
```

### Sorting plate (servos)

Three servos under the plate tilt it toward one of the three bins (two go down, one goes up).

Wiring:

| Pi 5 | PCA9685 |
| --- | --- |
| pin 1 (3.3V) | VCC |
| pin 3 (SDA) | SDA |
| pin 5 (SCL) | SCL |
| pin 6 (GND) | GND |

Servos A, B, C go on PCA9685 channels 0, 1, 2. The servos are powered from a separate 6 V supply on the PCA9685's V+ terminal, not from the Pi. Enable I2C with `sudo raspi-config` first.

```bash
python hardware/calibrate_servos.py   # find each servo's level angle
python hardware/plate.py               # tilt into each bin
```

## The model

The classifier demo uses [SoyoKaze83/trashnet-clf](https://huggingface.co/SoyoKaze83/trashnet-clf), a YOLOv8 classifier fine-tuned on the [TrashNet](https://github.com/garythung/trashnet) dataset. Its classes are cardboard, glass, metal, paper, plastic and trash.

Known limits:
- TrashNet has **no food or organics class**, so the demo can't pick compost yet.
- TrashNet photos are single items on a plain white background. Point the camera at a plain, light, evenly lit surface for the best results.

A model fine-tuned on photos taken on the bin's own plate is planned.

## Roadmap

- [x] Webcam classification demo on Raspberry Pi 5
- [x] Open-vocabulary detector with bounding boxes (YOLOE)
- [ ] Detector fine-tuned on open trash datasets plus photos from the bin
- [x] Feedback loop that saves labelled photos from real use
- [x] Servo plate driver and calibration tools (PCA9685)
- [ ] Custom dataset and fine-tuned model with a compost class
- [ ] Load cell to detect items and log weight diverted
- [ ] 3D-printable parts (STL files)

## License

[MIT](LICENSE)
