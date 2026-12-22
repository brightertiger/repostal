"""Values the training and evaluation steps share. Stdlib only: the scorer runs without torch.
The Rust crate (native/repostal) has its own copy of the labels, in the same order."""

# the label names, in the id order of every model, data file and prediction
LABELS = [
    "house", "category", "near", "house_number", "road", "unit", "level", "staircase",
    "entrance", "po_box", "postcode", "suburb", "city_district", "city", "island",
    "state_district", "state", "country_region", "country", "world_region",
]
LABEL_ID = {l: i for i, l in enumerate(LABELS)}

# Where an encoded text is cut, in pieces. Training lines are cut shorter than the texts of
# evaluation, pruning and the shipped bundle on purpose: the two are not one setting.
TRAIN_MAX_LENGTH = 128  # default of the config key max_length
MAX_LENGTH = 512

NOISE_WEIGHTS = (0.5, 0.3, 0.2)  # shares of noise levels 0, 1 and 2; default of noise_weights
