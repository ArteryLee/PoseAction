"""PoseAction: OpenPose proposals and AlphAction action recognition."""

LABELS = (
    "sneeze/cough",
    "staggering",
    "fall down",
    "headache",
    "chest pain",
    "back pain",
    "neck pain",
    "nausea/vomiting",
    "fan self",
    "yawn",
    "stretch oneself",
    "blow nose",
)
CODES = (*range(41, 50), 103, 104, 105)
PROFILES = tuple(
    f"resnet{base}_{head}"
    for base in ("50_4x16f", "101_8x8f")
    for head in ("baseline", "denseserial", "parallel", "serial")
    if not (base.startswith("101") and head in ("parallel", "serial"))
)
