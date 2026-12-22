"""Runs the real motion code against a fake PCA9685. No hardware needed.

    python -m pytest tests
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hardware"))
import bin_config as cfg
import gimbal as g

YAW, TILT = 4, 7
CAL = {"yaw": {"channel": YAW, "home_us": 1480.0, "us_per_deg": 7.3, "invert": False},
       "tilt": {"channel": TILT, "home_us": 1530.0, "us_per_deg": 6.7, "invert": True}}


class FakeChip:
    """Records (time, axis, degrees) for every pulse sent."""
    us_per_count = 20000 / 4096

    def __init__(self, clock, start=None):
        self.clock, self.us, self.log = clock, dict(start or {}), []

    def write(self, channel, us):
        assert cfg.PULSE_MIN_US <= us <= cfg.PULSE_MAX_US
        axis = {YAW: "yaw", TILT: "tilt"}[channel]
        self.us[channel] = us
        self.log.append((self.clock[0], axis, g.to_deg(CAL[axis], us)))

    def read(self, channel):
        return self.us.get(channel)


@pytest.fixture
def rig(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(g, "load_calibration", lambda: CAL)
    monkeypatch.setattr(g.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    def make(start=None, **kw):
        chip = FakeChip(clock, start)
        return g.Gimbal(driver=chip, **kw), chip, clock
    return make


def replay(log, yaw=0.0, tilt=0.0):
    """Every pose the machine passed through."""
    for t, axis, deg in log:
        if axis == "yaw":
            assert abs(tilt) < 1e-6, "yawed while tilted"
            yaw = deg
        else:
            tilt = deg
        yield t, yaw, tilt


@pytest.mark.parametrize("name,yaw,tilt", [
    ("recycling", 60, 80), ("organics", 0, -65), ("landfill", -60, 80), ("???", -60, 80)])
def test_dump_reaches_the_bin_and_comes_home(rig, name, yaw, tilt):
    gimbal, chip, _ = rig()
    chip.log.clear()
    gimbal.dump(name)
    poses = list(replay(chip.log))
    far = max(poses, key=lambda p: abs(p[2]))
    assert far[1] == pytest.approx(yaw)
    assert far[2] == pytest.approx(tilt)
    assert poses[-1][1:] == pytest.approx((0, 0))
    assert chip.us == {YAW: CAL["yaw"]["home_us"], TILT: CAL["tilt"]["home_us"]}


def test_no_faster_than_the_servo(rig):
    gimbal, chip, _ = rig()
    chip.log.clear()
    gimbal.dump("landfill")
    last = {"yaw": 0.0, "tilt": 0.0}
    for _, axis, deg in chip.log:
        # 300 deg/s is all the servo can do: 6 degrees per 20 ms step
        assert abs(deg - last[axis]) <= {"yaw": 3.7, "tilt": 6.1}[axis]
        last[axis] = deg


def test_timing(rig):
    gimbal, chip, clock = rig()
    t0 = clock[0]
    gimbal.yaw_to(-60)
    assert clock[0] - t0 == pytest.approx(0.5, abs=0.02)
    t0 = clock[0]
    gimbal.tilt_to(55)
    assert clock[0] - t0 == pytest.approx(0.5)


def test_clamped(rig):
    gimbal, chip, _ = rig(tilt=90)
    gimbal.yaw_to(400)
    assert gimbal.pos["yaw"] == 65
    gimbal.yaw_to(-400)
    assert gimbal.pos["yaw"] == -65
    gimbal.dump("recycling")
    assert max(d for _, a, d in chip.log if a == "tilt") == pytest.approx(80)
    with pytest.raises(ValueError):
        gimbal.tilt_to(float("nan"))


def test_no_yaw_while_tilted(rig):
    gimbal, _, _ = rig()
    gimbal.tilt_to(10)
    with pytest.raises(RuntimeError):
        gimbal.yaw_to(5)


def test_restart_after_a_crash_mid_dump(rig):
    """The chip still holds the old pulses: level first, slowly, then turn back."""
    start = {YAW: g.to_us(CAL["yaw"], 90), TILT: g.to_us(CAL["tilt"], -55)}
    _, chip, _ = rig(start)
    poses = list(replay(chip.log, 90, -55))
    yaws = [90] + [p[1] for p in poses]     # 90 is outside the limits now: still no jump
    assert max(abs(a - b) for a, b in zip(yaws, yaws[1:])) < 4
    assert poses[0][2] < -50 and poses[-1][1:] == pytest.approx((0, 0))


def test_dance_is_legal(rig):
    gimbal, chip, _ = rig()
    chip.log.clear()
    gimbal.dance()
    assert list(replay(chip.log))[-1][1:] == pytest.approx((0, 0))


def test_bad_calibration_is_refused():
    for bad in ({"us_per_deg": 3.0}, {"us_per_deg": 433 / 55}, {"home_us": 900.0}, {"channel": YAW}):
        with pytest.raises(SystemExit):
            g.check_calibration({**CAL, "tilt": {**CAL["tilt"], **bad}})


def test_cable_never_winds_up(rig):
    """No slip ring: yaw must stay in range and unwind after every sort."""
    gimbal, chip, _ = rig()
    chip.log.clear()
    for name in list(cfg.BINS) * 20:
        gimbal.dump(name)
        assert gimbal.pos["yaw"] == 0
    yaws = [d for _, axis, d in chip.log if axis == "yaw"]
    assert min(yaws) == pytest.approx(-60) and max(yaws) == pytest.approx(60)


def test_horn_mounted_off_centre():
    for off, fits in ((50, True), (-50, True), (100, False), (-100, False)):
        cal = {**CAL, "yaw": {**CAL["yaw"], "home_us": 1500 + off * 7.3}}
        if fits:
            g.check_calibration(cal)
        else:
            with pytest.raises(SystemExit):
                g.check_calibration(cal)


def test_dump_stops_dead_then_jerks(rig):
    gimbal, chip, _ = rig()
    chip.log.clear()
    gimbal.dump("recycling")
    tilts = [0.0] + [d for _, axis, d in chip.log if axis == "tilt"]
    hits = [i for i in range(1, len(tilts))
            if tilts[i] == pytest.approx(80) and tilts[i] - tilts[i - 1] > 4]
    assert len(hits) == 1 + cfg.JERK_TIMES      # still at full speed on arrival


def test_tilt_option_cannot_hit_the_back_bin(rig):
    gimbal, chip, _ = rig(tilt=80)
    chip.log.clear()
    gimbal.dump("organics")
    assert min(d for _, axis, d in chip.log if axis == "tilt") == pytest.approx(-65)


def test_hand_aimed_bin(rig, monkeypatch):
    monkeypatch.setattr(g, "load_calibration", lambda: {**CAL, "bin_yaw": {"landfill": -74}})
    gimbal, chip, _ = rig()
    chip.log.clear()
    gimbal.dump("landfill")
    assert min(d for _, axis, d in chip.log if axis == "yaw") == pytest.approx(-74)
    gimbal.yaw_to(-400)
    assert gimbal.pos["yaw"] == -74


def test_old_quick_calibration_follows_travel_deg(tmp_path, monkeypatch):
    import json
    old = {axis: {**CAL[axis], "us_per_deg": 2000 / 300} for axis in CAL}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({**old, "bin_yaw": {"landfill": -70}}))
    monkeypatch.setattr(cfg, "CALIBRATION_FILE", path)
    for _ in range(2):      # again after being saved in the new form
        cal = g.load_calibration()
        assert cal["yaw"]["us_per_deg"] == pytest.approx(2000 / 270)
        assert cal["tilt"]["us_per_deg"] == pytest.approx(2000 / 300)
        assert "bin_yaw" not in cal
        path.write_text(json.dumps(cal))
