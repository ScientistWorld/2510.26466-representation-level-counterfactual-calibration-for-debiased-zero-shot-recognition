"""Minimal watermark transform shim for optional official scripts."""

CARTON_CLASS_INDEX = []


class AddWatermark:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, image):
        return image
