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
| 2 × Studica 75002 servos + PCA9685 driver + 5–6 V supply (≥ 3 A) | gimbal: yaw and tilt |
| 16x2 HD44780 LCD, optional | shows the chosen bin |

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

Runs a YOLO detector you trained yourself. Press SPACE to sort the current item, then answer in the terminal whether the bin was right; if not, pick the real class. Each answer saves the photo with a YOLO-format label to `collected/`, ready to add to the next training run, and logs the decision to `collected/decisions.csv` so you can measure real-world accuracy. Use `--no-feedback` to just sort, and `--auto` to run hands-free. In auto mode it waits until the model sees something, watches it for 3 seconds (`--hold`), and sorts into the bin most frames agreed on. A box that flickers in and out is ignored as a hallucination, and frames that keep disagreeing send the item to landfill. After each sort it waits 5 seconds (`--cooldown`) before looking again. `--trigger motion` instead compares frames to a photo of the empty plate taken at startup, which also catches items the model can't box (press `r` to retake that photo).

Add `--servo` to tilt the plate into the chosen bin. Without it, the plate's moves are only printed. Add `--lcd` to show the result on the screen (`--lcd 0x27` for an I2C backpack instead), and `--headless` to run without a camera window.

The camera opens at 1280x720 by default, which uses the full width of most webcams' sensors (640x480 crops the middle and looks zoomed in). Use `--width`/`--height` to change it.

**Speed on the Pi:** PyTorch weights are slow on the Pi's CPU. Export the model to NCNN once on the Pi, then point `--model` at the folder; it's usually 2–3× faster with the same accuracy:

```bash
yolo export model=best.pt format=ncnn imgsz=640
python vision/sort_demo.py --model best_ncnn_model --auto --servo
```

A smaller `--imgsz` (e.g. 416) is faster again, at some cost to accuracy on small items.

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

### Gimbal (servos)

A yaw servo in the base turns the whole yoke, and a tilt servo on the yoke tips the tray. The tray dumps off either end, so yaw lines it up with a bin and the sign of the tilt picks the end. One end tips further than the other on this build, so that strong end does recycling and trash:

| Bin | Where | Yaw | Tilt |
| --- | --- | --- | --- |
| Recycling | front right | +60° | +80° |
| Trash (`landfill`) | front left | −60° | +80° |
| Compost (`organics`) | back, by the camera | 0° | −65° |

Yaw HOME (0°): stand in front, where the two front bins meet. The strong end of the tray points straight at you. The yaw servo turns less to the left than to the right, so HOME sits 35° right of its middle; `python hardware/calibrate.py refit` holds the servo there while you put the yoke on, then walks through the rest.

Every angle is clamped to yaw ±65° and tilt ±80°. The back bin stops at 65° because the tray touches at 70° there. Only one servo moves at a time, yaw only moves while the tray is level, and moves are ramped, except that each dump stops dead and then jerks forward three more times to throw stuck items off. The numbers are in `hardware/bin_config.py`.

Wiring:

| Pi 5 | PCA9685 |
| --- | --- |
| pin 1 (3.3V) | VCC |
| pin 3 (SDA) | SDA |
| pin 5 (SCL) | SCL |
| pin 6 (GND) | GND |

The servos are powered from the separate 5–6 V supply on the PCA9685's V+ terminal, not from the Pi. Enable I2C with `sudo raspi-config` first.

**Tilt servo cable.** There's no slip ring, so this cable twists as the yoke turns. It can't wind up: yaw stays within ±65° and always unwinds back to 0. Run the cable up close to the yaw axis with a slack loop, and clip it to the base and the yoke while the tray is at HOME, the middle of its travel. Both servos must be in standard mode: in continuous mode the yaw would keep spinning and wrap the cable.

**Homing.** `python hardware/zero_servos.py` sends both servos to the middle of their travel. The horns don't have to line up: `calibrate.py` measures where HOME really is and saves the offset. Each HOME can be tens of degrees off the servo's middle, as long as its travel still fits.

**First-time setup**, with the tray empty:

1. Level the tray by hand, pointing at HOME, *then* switch on the servo power. A hobby servo can't report where it is, so its first move after power-on is a jump, not a ramp.
2. `python hardware/calibrate.py`. Enter the PCA9685 channel each servo is plugged into, jog each servo to HOME and press Enter, then to a known angle (+60° yaw, +55° tilt, using a phone level) and press Enter. This saves the HOME pulse, the µs per degree and the direction to `hardware/calibration.json`.
3. It then moves each axis +10° and asks if it went the right way: +tilt lowers the open end nearest you, +yaw swings it to your right. Answer `n` and it flips that axis's invert flag and asks again.
4. `python hardware/gimbal.py --test` dumps into each bin and comes home, waiting for Enter before each.

If the tray is crooked at HOME, or stops short of a bin or turns past it, run `python hardware/calibrate.py aim`. It goes to HOME and each bin; nudge it into line and press Enter. Add a name (`aim landfill`) to redo just one.

`python hardware/gimbal.py --dry-run` prints the moves without hardware, and `python -m pytest tests` checks the motion rules.

### Cloud second opinion (optional)

The local model is good at *finding* an item but can be confidently wrong
about *what* it is when it has never seen something like it. With `--cloud`,
YOLO still spots the item, then a close-up and a photo of the whole plate are
sent to OpenAI's [Decisions API](https://developers.openai.com/api/docs/guides/decisions).
The cloud names the object from a list of everyday items ("crumpled paper",
"aluminum or steel can", ...) and the bin comes from the `OBJECTS` table in
`vision/cloud_classifier.py`, so edit that table for your area. If it can't
name the object, it picks the bin directly. Answers below `--cloud-threshold`
(default 0.5) go to landfill. The local model never makes the final call: if
the cloud can't be reached (one retry, `--cloud-timeout` 12 s each) the item
goes to landfill, or to the local model's guess with `--offline local`.
`collected/last_cloud.jpg` is the close-up the cloud last saw.

With `--cloud` the trigger defaults to `hybrid`: a sort starts when the model
has seen an item for 3 seconds *or* when something lands on the plate and
stops moving, so items the local model can't see still reach the cloud. The
same call checks that there really is an item, so a false alarm doesn't tilt
the plate. Keep the plate empty for the first couple of seconds after
starting; press `r` to retake the empty-plate photo.

Put the API key in a file outside the repo. The sorter reads it from there,
so it also works for the start-on-boot service:

```bash
pip install openai
mkdir -p ~/.config/trashbin
nano ~/.config/trashbin/openai.env     # one line: OPENAI_API_KEY=sk-...
chmod 600 ~/.config/trashbin/openai.env
python vision/sort_demo.py --model best_ncnn_model --auto --servo --no-feedback --lcd --cloud
```

**Learning from the cloud.** In auto mode every sort saves the photo taken
just before the plate tilts. With `--cloud` the same request also asks which
of the local model's classes the item is. When the cloud is sure and that
class belongs in the bin it chose, the photo is saved to `collected/images/`
and `collected/labels/` with the local model's box, so
`training/retrain.py --collected collected` can learn from it. Doubtful ones
go to `collected/unlabeled/` for you to label by hand, and every sort is
listed in `collected/sorts.csv`. Look through the labeled photos before
retraining: a wrong label teaches the model the wrong thing. Over a few
retrains the local model should agree with the cloud more often (check the
"agrees / overrode" column), and once it mostly agrees you can drop `--cloud`.

`python vision/report_card.py`
shows, per item type, how often the local model matched the cloud. With
`--independent`, item types it has matched on at least 30 sorts at 95% or
more are sorted without a cloud call (it still checks 1 in 10 of them), so
the cloud bill shrinks as the local model improves. Its own unchecked answers
are never saved as labels, so it can't teach itself its own mistakes.

It costs roughly a thousand input tokens per item, a small fraction of a
cent. Photos of each item are sent to OpenAI, so don't use it where that
isn't okay.

### Status screen (LCD)

A 16x2 HD44780 character LCD shows a smiley while idle and the chosen bin after each sort. The plain 16-pin version is wired straight to the Pi in 4-bit mode:

| LCD pin | Connect to |
| --- | --- |
| 1 VSS, 5 RW | GND |
| 2 VDD | 5 V (Pi pin 2) |
| 3 V0 (contrast) | middle leg of a 10k potentiometer (outer legs to 5 V and GND) |
| 4 RS | GPIO22 (pin 15) |
| 6 E | GPIO17 (pin 11) |
| 11 D4 / 12 D5 / 13 D6 / 14 D7 | GPIO25 / 24 / 23 / 18 (pins 22 / 18 / 16 / 12) |
| 15 A / 16 K (backlight) | 5 V / GND, if your module has a backlight resistor |

RW must go to GND so the LCD never drives 5 V back into the Pi's 3.3 V pins. Change `GPIO_PINS` in `hardware/lcd.py` if you wire it differently.

```bash
python hardware/lcd.py                 # shows a test message, the smiley, then a result
```

An LCD with a PCF8574 I2C backpack also works: plug it into the PCA9685's second header and use `--lcd 0x27` (or `0x3f`; check with `i2cdetect -y 1`).

### Easter eggs

In auto mode, while nothing is on the plate:

- The LCD alternates the smiley with recycling facts (each one sourced in
  `vision/idle_fun.py`) and a count of what it has sorted so far.
- After 4.5 minutes idle the plate does a little dance once (`--idle-dance
  SECONDS`, 0 = never).
- Hold up a QR code that says `trashbin:dance` and it dances on demand. Hold
  it above the plate rather than leaving it on top; the bin won't try to sort it.

`python hardware/gimbal.py --dance` tests the dance on its own, and `--no-fun`
turns all of this off.

### Start on boot

```bash
bash deploy/install_service.sh            # sorts with --auto --servo --lcd --headless
journalctl -u trashbin -f                 # watch its output
bash deploy/install_service.sh --remove   # undo
```

It uses `best_ncnn_model/` if it exists, else `best.pt`, both in the repo folder. Calibrate the servos before enabling it.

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
- [x] LCD status screen and start on boot
- [ ] Custom dataset and fine-tuned model with a compost class
- [ ] Load cell to detect items and log weight diverted
- [ ] 3D-printable parts (STL files)

## License

[MIT](LICENSE)
