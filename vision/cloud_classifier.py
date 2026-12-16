"""Second opinion from a cloud vision model (OpenAI Decisions API).

The local YOLO model still finds the item and decides *when* to sort. Once it
has, this sends one cropped photo of the item and asks which bin it belongs
in, using the local rules below. One call per item, so it costs fractions of
a cent and the network delay only happens once.

If there's no API key, no internet, or the call is slow or fails, the caller
falls back to the local model's answer, so the bin keeps working offline.

The same call also names the item's material using the local model's own
classes, so every sorted photo can be saved as a training label and the
local model can learn from the cloud over time.

The API key is read from OPENAI_API_KEY, or else from KEY_FILE below, so it
lives outside the repo and also works for the start-on-boot service:

    mkdir -p ~/.config/trashbin
    echo 'OPENAI_API_KEY=sk-...' > ~/.config/trashbin/openai.env
    chmod 600 ~/.config/trashbin/openai.env
    python vision/sort_demo.py --model best.pt --auto --cloud
"""
import base64
import os
from pathlib import Path

import cv2

MODEL = "gpt-6-luna"
KEY_FILE = Path.home() / ".config" / "trashbin" / "openai.env"

# Hints for the material question, keyed by the local model's class names
# (lower case). Classes not listed here are sent with no description.
MATERIAL_HINTS = {
    "paper": "paper, sticky notes, envelopes, paper bags, crumpled paper",
    "cardboard": "cardboard boxes, cereal boxes, paperboard",
    "plastic": "plastic bottles, jugs, tubs, clamshells, plastic bags",
    "metal": "cans, foil, metal lids",
    "glass": "glass bottles and jars",
    "biodegradable": "food, peels, used tissues, napkins, paper towels",
    "landfill": "wrappers, chip bags, cutlery, straws, pens, styrofoam, mixed or dirty items",
}

# Toronto's rules (toronto.ca "What goes in my Blue Bin / Green Bin").
# Edit these for your city.
CHOICES = [
    {"value": "recycling",
     "description": "Blue Bin: clean plastic bottles, jugs and tubs, plastic shopping "
                    "bags, metal cans and foil, glass bottles and jars, paper, "
                    "cardboard, paper coffee cups, cartons."},
    {"value": "organics",
     "description": "Green Bin: food scraps, used tissues, paper towels and napkins, "
                    "soiled paper food packaging."},
    {"value": "landfill",
     "description": "Garbage: chip bags and candy wrappers, plastic cutlery and straws, "
                    "pens, styrofoam, anything dirty, mixed-material or unclear."},
]
# catches the local model "seeing" an item on an empty plate
ITEM_CHECK = ("Is there an actual object in this photo that someone has put down to "
              "throw away? Answer false for an empty plate, a shadow, a reflection, "
              "a pattern, or only the background.")
INSTRUCTIONS = ("A single item has been placed on a sorting plate. Which Toronto bin "
                "does it belong in? If you can't tell what it is, choose landfill.")


class CloudClassifier:
    def __init__(self, timeout: float = 4.0):
        from openai import OpenAI
        key = os.environ.get("OPENAI_API_KEY") or read_key_file()
        if not key:
            raise SystemExit(f"--cloud needs an API key: set OPENAI_API_KEY or put "
                             f"OPENAI_API_KEY=sk-... in {KEY_FILE}")
        self.client = OpenAI(api_key=key, timeout=timeout, max_retries=0)

    @staticmethod
    def crop(frame, box_xywhn, pad: float = 0.25):
        """Cut the item out with some margin, so the model sees it up close."""
        if box_xywhn is None:
            return frame
        h, w = frame.shape[:2]
        x, y, bw, bh = (float(v) for v in box_xywhn)
        bw, bh = bw * (1 + pad), bh * (1 + pad)
        x0, x1 = int(max(0, (x - bw / 2) * w)), int(min(w, (x + bw / 2) * w))
        y0, y1 = int(max(0, (y - bh / 2) * h)), int(min(h, (y + bh / 2) * h))
        return frame[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else frame

    def classify(self, image, classes=()):
        """Ask for the bin and, if classes are given, the material.

        Returns {"bin", "bin_conf", "material", "material_conf", "item_prob"}
        (material is None when not asked or refused; item_prob is the chance
        that there is really an item on the plate), or None if the call failed."""
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        url = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii")
        try:
            decision = self.client.decisions.create(
                model=MODEL,
                input=[{"role": "user", "content": [
                    {"type": "input_text", "text": "Photo of the item on the plate."},
                    {"type": "input_image", "image_url": url, "detail": "low"},
                ]}],
                questions=questions(classes),
            )
            answers = {a.name: a for a in decision.answers}
            answer = answers.get("bin")
            if answer is None or answer.type != "choice":   # the model declined
                print("cloud classifier refused; using the local model")
                return None
            out = {"bin": str(answer.choice), "bin_conf": float(answer.confidence),
                   "material": None, "material_conf": 0.0, "item_prob": 1.0}
            material = answers.get("material")
            if material is not None and material.type == "choice":
                out["material"] = str(material.choice)
                out["material_conf"] = float(material.confidence)
            item = answers.get("item")
            if item is not None and item.type == "predicate":
                out["item_prob"] = float(item.probability)
            return out
        except Exception as e:   # offline, timeout, bad key: let the caller fall back
            print(f"cloud classifier failed ({type(e).__name__}: {e}); using the local model")
            return None


def questions(classes) -> list:
    qs = [{"type": "choice", "name": "bin", "instructions": INSTRUCTIONS, "choices": CHOICES},
          {"type": "predicate", "name": "item", "instructions": ITEM_CHECK}]
    if len(classes) >= 2:
        choices = []
        for name in classes:
            hint = MATERIAL_HINTS.get(name.lower())
            choices.append({"value": name, **({"description": hint} if hint else {})})
        qs.append({"type": "choice", "name": "material", "choices": choices,
                   "instructions": "Which category best describes the main item on the plate?"})
    return qs


def read_key_file():
    try:
        for line in KEY_FILE.read_text().splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() in ("OPENAI_API_KEY", "export OPENAI_API_KEY") and value.strip():
                return value.strip().strip("'\"")
    except OSError:
        pass
    return None
