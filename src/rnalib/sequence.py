from typing import Optional

from rnalib.constants import Alphabet, SEQUENCE_MAX_PRINT_LENGTH

def is_valid_sequence(sequence: str) -> bool:
    return set(sequence) <= Alphabet

class Sequence:
    sequence: str
    family: str
    name: str

    def __init__(self, string: str, family: Optional[str] = None, name: Optional[str] = None):
        assert is_valid_sequence(string), f'invalid alphabet {set(string)}'
        self.sequence = string
        self.family= family
        self.name = name

    def __len__(self) -> int: return len(self.sequence)

    def __getitem__(self, index): return self.sequence[index]

    def __str__(self) -> str:
        if len(self) > SEQUENCE_MAX_PRINT_LENGTH:
            return f'Sequence(family={self.family}, name={self.name}, length={len(self)}, seq={self.sequence[:SEQUENCE_MAX_PRINT_LENGTH]}...)'
        return f'Sequence(family={self.family}, name={self.name}, length={len(self)}, seq={self.sequence[:SEQUENCE_MAX_PRINT_LENGTH]})'