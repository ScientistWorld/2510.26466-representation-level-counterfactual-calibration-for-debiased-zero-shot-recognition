"""Placeholder for optional official COCO-GB loader.

The packaged reproduction currently targets Waterbirds.  This class exists so
the cloned official scripts import cleanly; COCO-GB data support can be added
later without touching evaluation code.
"""


class COCO_GB_V1_dataset:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("COCO-GB is not packaged in this reproduction.")
