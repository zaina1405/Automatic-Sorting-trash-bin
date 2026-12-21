"""Second opinion from a cloud vision model (OpenAI Decisions API).

The local YOLO model still finds the item and decides *when* to sort. Once it
has, this sends one cropped photo of the item and asks which bin it belongs
in, using the rules below. One call per item, so it costs fractions of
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

# The cloud first names the object from this list; the bin then comes from
# this table, not from the model, so the rules are the same every time.
# Edit to match your area or add things you often throw out.
OBJECTS = {
    "aluminum or steel can": "recycling",
    "plastic bottle": "recycling",
    "glass bottle or jar": "recycling",
    "sheet of paper": "recycling",
    "crumpled paper": "recycling",
    "sticky note": "recycling",
    "envelope or mail": "recycling",
    "newspaper or magazine": "recycling",
    "cardboard box or piece": "recycling",
    "paper coffee cup": "recycling",
    "drink carton or juice box": "recycling",
    "plastic food tub or clamshell": "recycling",
    "aluminum foil": "recycling",
    "fruit or vegetable scraps": "organics",
    "food leftovers": "organics",
    "used tissue or napkin": "organics",
    "paper towel": "organics",
    "coffee grounds or tea bag": "organics",
    "chip bag or candy wrapper": "landfill",
    "plastic cutlery": "landfill",
    "straw": "landfill",
    "pen, pencil or marker": "landfill",
    "styrofoam": "landfill",
    "receipt": "landfill",
    "plastic wrap or film": "landfill",
    "rubber band, tape or sticker": "landfill",
    "phone or electronics": "landfill",
    "battery": "landfill",
    "clothing or fabric": "landfill",
    # suspicious: we can't see what's inside, so never risk a clean bin on it
    "paper bag": "landfill",
    "plastic shopping bag": "landfill",
    "tied or filled bag": "landfill",
    "item wrapped in something else": "landfill",
    "closed container with unknown contents": "landfill",
    "something else": None,          # fall back to the bin question
}
OBJECT_INSTRUCTIONS = "What is the item on the tray? Pick the closest match."

# Used when the object is "something else" or the cloud isn't sure what it is.
CHOICES = [
    {"value": "recycling",
     "description": "Blue Bin: paper of any kind (sheets, crumpled or torn paper, "
                    "sticky notes, envelopes, newspaper), cardboard and "
                    "boxes, metal and aluminum cans, foil, plastic bottles, jugs, tubs "
                    "and clamshells, glass bottles and jars, "
                    "paper coffee cups, cartons. Light wear or wrinkles are fine."},
    {"value": "organics",
     "description": "Green Bin: food scraps, used tissues, paper towels and napkins, "
                    "soiled paper food packaging."},
    {"value": "landfill",
     "description": "Garbage: chip bags and candy wrappers, plastic cutlery and straws, "
                    "pens, styrofoam, receipts (thermal paper), electronics, and "
                    "containers caked with food or grease. Also any bag, any wrapped "
                    "item, and any closed container whose contents you can't see."},
]
# catches the local model "seeing" an item on an empty tray
ITEM_CHECK = ("Is there any physical object resting on the tray (food, fruit, packaging, "
              "a cup, paper, anything at all), whether or not it looks like trash? "
              "Answer false only for an empty tray, a shadow, a reflection, or background.")
INSTRUCTIONS = ("Someone has put one item on a sorting tray. The first image is a "
                "close-up of it, the second shows the whole tray. Which bin does it "
                "belong in? Decide by what the item is made of: obviously recyclable "
                "things go in recycling, food and soiled paper in organics, and "
                "landfill is only for things that are clearly garbage or that you "
                "really can't identify.")


class CloudClassifier:
    def __init__(self, timeout: float = 12.0):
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

    def classify(self, image, classes=(), whole=None):
        """Ask for the bin and, if classes are given, the material.

        Returns {"bin", "bin_conf", "object", "object_conf", "material",
        "material_conf", "item_prob"}
        (material is None when not asked or refused; item_prob is the chance
        that there is really an item on the tray), or None if the call failed."""
        parts = [{"type": "input_text", "text": "Close-up of the item on the tray:"},
                 {"type": "input_image", "image_url": data_url(image), "detail": "high"}]
        if whole is not None:
            parts += [{"type": "input_text", "text": "The whole tray:"},
                      {"type": "input_image", "image_url": data_url(whole), "detail": "low"}]
        try:
            decision = self.client.decisions.create(
                model=MODEL,
                input=[{"role": "user", "content": parts}],
                questions=questions(classes),
            )
            answers = {a.name: a for a in decision.answers}
            answer = answers.get("bin")
            if answer is None or answer.type != "choice":   # the model declined
                print("cloud classifier refused to answer")
                return None
            out = {"bin": str(answer.choice), "bin_conf": float(answer.confidence),
                   "material": None, "material_conf": 0.0, "item_prob": 1.0,
                   "object": None, "object_conf": 0.0}
            obj = answers.get("object")
            if obj is not None and obj.type == "choice":
                out["object"], out["object_conf"] = str(obj.choice), float(obj.confidence)
            material = answers.get("material")
            if material is not None and material.type == "choice":
                out["material"] = str(material.choice)
                out["material_conf"] = float(material.confidence)
            item = answers.get("item")
            if item is not None and item.type == "predicate":
                out["item_prob"] = float(item.probability)
            return out
        except Exception as e:   # offline, timeout, bad key: let the caller fall back
            print(f"cloud classifier failed ({type(e).__name__}: {e})")
            return None


def data_url(image, max_side: int = 768) -> str:
    h, w = image.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        image = cv2.resize(image, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii")


def questions(classes) -> list:
    qs = [{"type": "choice", "name": "bin", "instructions": INSTRUCTIONS, "choices": CHOICES},
          {"type": "choice", "name": "object", "instructions": OBJECT_INSTRUCTIONS,
           "choices": [{"value": name} for name in OBJECTS]},
          {"type": "predicate", "name": "item", "instructions": ITEM_CHECK}]
    if len(classes) >= 2:
        choices = []
        for name in classes:
            hint = MATERIAL_HINTS.get(name.lower())
            choices.append({"value": name, **({"description": hint} if hint else {})})
        qs.append({"type": "choice", "name": "material", "choices": choices,
                   "instructions": "Which category best describes the main item on the tray?"})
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
