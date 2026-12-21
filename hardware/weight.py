"""Rough weight check: how much current the tilt servo needs to hold the item.

No load cell. At HOME the tray tips to +10 degrees and holds; the current over
an empty tray's grows with how heavy and how off-centre the item is. The servo
is geared 300:1, so friction carries part of the load: treat this as "light or
heavy", not grams, and tune MAX_EXTRA_MA in bin_config.py with real items.

Needs: pip install adafruit-circuitpython-ina219, the INA219's A0 pad bridged
(address 0x41), and one run of: python hardware/calibrate.py baseline
"""
import time

import bin_config as cfg


class WeightCheck:
    def __init__(self, gimbal, sensor=None):
        self.gimbal = gimbal
        if sensor is None:
            import board
            from adafruit_ina219 import INA219
            sensor = INA219(board.I2C(), addr=cfg.INA219_ADDRESS)
        self.sensor = sensor

    def read_ma(self) -> float:
        """Tip, hold, average the current, level again."""
        self.gimbal.tilt_to(cfg.WEIGH_TILT)
        try:
            self.gimbal.wait(cfg.WEIGH_HOLD_S)
            total = 0.0
            for _ in range(cfg.WEIGH_SAMPLES):
                total += abs(self.sensor.current)   # mA; sign depends on wiring
                time.sleep(0.01)
        finally:
            self.gimbal.tilt_to(0)
        return total / cfg.WEIGH_SAMPLES

    def suspicious(self, material: str | None) -> bool:
        """True if the item pulls more current than that material should."""
        extra = self.read_ma() - self.gimbal.cal["baseline_ma"]
        limit = cfg.MAX_EXTRA_MA.get((material or "").lower())
        print(f"weight check: {material} drew {extra:+.0f} mA over empty (limit {limit})")
        return limit is not None and extra > limit
