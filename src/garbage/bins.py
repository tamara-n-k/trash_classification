"""Classes and class-to-bin mapping. Keep in sync with README section 4."""

# Order = label index used by the model. Never reorder after training.
CLASSES = [
    "battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
    "metal", "paper", "plastic", "shoes", "trash", "white-glass",
]

BINS = ["blanco", "verde", "negro", "peligro"]

CLASS_TO_BIN = {
    "plastic": "blanco",
    "paper": "blanco",
    "cardboard": "blanco",
    "metal": "blanco",
    "white-glass": "blanco",
    "green-glass": "blanco",
    "brown-glass": "blanco",
    "clothes": "blanco",   # to confirm with the team
    "shoes": "blanco",     # to confirm with the team
    "biological": "verde",
    "trash": "negro",
    "battery": "peligro",
}

# class index -> bin index, e.g. for computing bin accuracy from class predictions
CLASS_IDX_TO_BIN_IDX = [BINS.index(CLASS_TO_BIN[c]) for c in CLASSES]

assert set(CLASS_TO_BIN) == set(CLASSES)
