DIGIT_CLASSNAMES = [str(i) for i in range(10)]

OFFICE31_CLASSNAMES = [
    "back_pack", "bike", "bike_helmet", "bookcase", "bottle", "calculator", "desk_chair",
    "desk_lamp", "desktop_computer", "file_cabinet", "headphones", "keyboard", "laptop_computer",
    "letter_tray", "mobile_phone", "monitor", "mouse", "mug", "paper_notebook", "pen",
    "phone", "printer", "projector", "punchers", "ring_binder", "ruler", "scissors",
    "speaker", "stapler", "tape_dispenser", "trash_can",
]

PACS_CLASSNAMES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]

PROMPT_TEMPLATES = {
    "digits": [
        "a photo of the digit {}.",
        "an image of the handwritten digit {}.",
    ],
    "office": [
        "a photo of a {}.",
        "a clean product photo of a {}.",
        "an image of a {} object.",
    ],
    "pacs": [
        "a photo of a {}.",
        "a sketch of a {}.",
        "an artistic image of a {}.",
    ],
}


def normalize_classname(name: str) -> str:
    return name.replace("_", " ")


def get_templates(dataset_name: str):
    if dataset_name in {"mnist_usps", "svhn_mnist"}:
        return PROMPT_TEMPLATES["digits"]
    if dataset_name.startswith("pacs"):
        return PROMPT_TEMPLATES["pacs"]
    return PROMPT_TEMPLATES["office"]
