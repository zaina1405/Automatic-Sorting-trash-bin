"""Second opinion from a cloud vision model (OpenAI Decisions API).

The local YOLO model still finds the item and decides *when* to sort. Once it
has, this sends one cropped photo of the item and asks which bin it belongs
in, using the local rules below. One call per item, so it costs fractions of
a cent and the network delay only happens once.

If there's no API key, no internet, or the call is slow or fails, the caller
falls back to the local model's answer, so the bin keeps working offline.

    export OPENAI_API_KEY=sk-...     # never commit this
    python vision/sort_demo.py --model best.pt --auto --cloud
"""
import base64
import os

import cv2

MODEL = "gpt-6-luna"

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
INSTRUCTIONS = ("A single item has been placed on a sorting plate. Which Toronto bin "
                "does it belong in? If you can't tell what it is, choose landfill.")


class CloudClassifier:
    def __init__(self, timeout: float = 4.0):
        from openai import OpenAI
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("--cloud needs OPENAI_API_KEY set in the environment")
        self.client = OpenAI(timeout=timeout, max_retries=0)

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

    def classify(self, image):
        """Returns (bin, confidence), or None if the call failed."""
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
                questions=[{"type": "choice", "name": "bin",
                            "instructions": INSTRUCTIONS, "choices": CHOICES}],
            )
            answer = decision.answers[0]
            if answer.type != "choice":      # the model declined to answer
                print("cloud classifier refused; using the local model")
                return None
            return str(answer.choice), float(answer.confidence)
        except Exception as e:   # offline, timeout, bad key: let the caller fall back
            print(f"cloud classifier failed ({type(e).__name__}: {e}); using the local model")
            return None
