"""When to sort, what counts as suspicious, and the stuck-item retry."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "hardware"), str(ROOT / "vision")]
from decision import Decision, Guess, SortLoop, TrayWatch, count_items

FPS = 5
R = Guess("recycling", "PLASTIC", 0.9, 1)
C = Guess("organics", "BIODEGRADABLE", 0.9, 1)
WEAK = Guess("recycling", "PLASTIC", 0.5, 1)


def judging():
    loop = SortLoop()
    loop.update(0, False, 1)
    loop.update(0, True, 0)
    assert loop.state == "settling"
    loop.update(0, True, 0.4)
    assert loop.state == "settling"
    loop.update(0, True, 0.5)
    assert loop.state == "judging"
    return loop


def feed(loop, guesses):
    for i, guess in enumerate(guesses, 1):
        out = loop.update(i / FPS, True, 1, guess)
        if out:
            return i, out
    return None, None


def test_five_in_a_row():
    n, d = feed(judging(), [R] * 9)
    assert (n, d.bin, d.why) == (5, "recycling", "agreed")
    n, d = feed(judging(), [R] * 4 + [WEAK] + [R] * 9)
    assert (n, d.bin) == (10, "recycling")


@pytest.mark.parametrize("guesses,why", [
    ([WEAK] * 99, "unsure"),
    ([Guess()] * 99, "unsure"),         # the model sees nothing at all
    ([R, C] * 50, "flipping"),
    ([Guess("recycling", "PLASTIC", 0.9, 2)] * 99, "several")])
def test_suspicious_goes_to_trash(guesses, why):
    n, d = feed(judging(), guesses)
    assert (d.bin, d.why) == ("landfill", why)
    assert n <= 3 * FPS


def test_moving_or_removed_restarts():
    loop = judging()
    feed(loop, [R] * 4)
    loop.update(1, True, 0)
    assert loop.state == "settling"
    loop.update(1, False, 0)
    assert loop.state == "ready"


def test_stuck_item_retries_once_then_stops():
    loop = judging()
    feed(loop, [R] * 5)
    loop.dumped()
    assert loop.update(5, True, 0.2) is None
    assert loop.update(6, True, 0.5) == "retry"
    loop.dumped()
    assert loop.update(7, True, 0.5) == "fault"
    for t in range(8, 50):
        assert loop.update(t, True, 9, R) is None
    assert loop.update(50, False, 1) is None
    assert loop.update(52, False, 2) == "cleared"
    # and the next item gets its own retry
    loop.update(53, True, 0.5)
    assert isinstance(feed(loop, [R] * 300)[1], Decision)
    loop.dumped()
    assert loop.update(999, True, 0.5) == "retry"


def test_count_items():
    assert count_items([]) == 0
    assert count_items([(0, 0, 10, 10), (1, 1, 9, 9)]) == 1     # two boxes, one item
    assert count_items([(0, 0, 10, 10), (20, 0, 30, 10)]) == 2


def test_tray_watch():
    empty = np.full((720, 1280, 3), 200, np.uint8)
    item = empty.copy()
    item[300:400, 700:900] = 30
    outside = empty.copy()
    outside[:, :200] = 30               # someone walks past beside the tray
    watch = TrayWatch(roi=(0.25, 0.0, 0.75, 1.0))
    watch.set_reference(empty)
    for i in range(4):
        watch.update(i * 0.2, outside if i % 2 else empty)
    assert not watch.occupied and watch.still_for >= 0.5
    watch.update(1.0, item)
    assert watch.occupied and watch.still_for == 0
    watch.update(1.5, item)
    assert watch.still_for == pytest.approx(0.5)
    x, y, w, h = watch.item_box(item)
    assert (x, y) == (pytest.approx(800 / 1280, abs=0.02), pytest.approx(350 / 720, abs=0.02))
    assert (w, h) == (pytest.approx(200 / 1280, abs=0.03), pytest.approx(100 / 720, abs=0.04))
