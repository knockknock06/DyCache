"""Systolic array dimensions for the throughput simulator."""


class Accelerator:
    def __init__(self, array_height: int, array_width: int):
        self.systolic_config = {
            "array_height": array_height,
            "array_width": array_width,
        }
