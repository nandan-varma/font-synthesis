import numpy as np

alphabet = [
    '\x00', ' ', '!', '"', '#', "'", '(', ')', ',', '-', '.',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';',
    '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K',
    'L', 'M', 'N', 'O', 'P', 'R', 'S', 'T', 'U', 'V', 'W', 'Y',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
    'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x',
    'y', 'z',
]

VOCAB_SIZE = len(alphabet)
MAX_STROKE_LEN = 1200
MAX_CHAR_LEN = 75

_alpha_to_num = {c: i for i, c in enumerate(alphabet)}


def encode(text: str) -> np.ndarray:
    """Encode text to alphabet indices, null-terminated.

    Raises ValueError if text contains characters outside the supported
    alphabet.
    """
    invalid = sorted({c for c in text if c not in _alpha_to_num})
    if invalid:
        raise ValueError(
            f"Unsupported characters {invalid!r}; valid characters are "
            f"{''.join(alphabet[1:])!r}"
        )
    return np.array([_alpha_to_num[c] for c in text] + [0], dtype=np.int64)
