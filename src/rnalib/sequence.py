from typing import Optional

from rnalib.constants import Alphabet, SEQUENCE_MAX_PRINT_LENGTH

def _sequence_is_valid_RNA(sequence: str) -> bool:
    return set(sequence) <= Alphabet

class Sequence:
    sequence: str
    family: str
    name: str

    max_print_length: int = SEQUENCE_MAX_PRINT_LENGTH 

    def __init__(self, string: str, family: Optional[str] = None, name: Optional[str] = None):
        assert _sequence_is_valid_RNA(string), f'invalid alphabet {set(string)}'
        self.sequence = string
        self.family= family
        self.name = name

    def __len__(self) -> int:
        return len(self.sequence)

    def __getitem__(self, index):
        return self.sequence[index]

    def __eq__(self, value):
        return self.sequence == value.sequence

    def __str__(self) -> str:
        if self.name: string = f'RNA sequence {self.name} of length {len(self)}: {self.sequence[:self.max_print_length]}'
        else: string = f'RNA sequence of length {len(self)}: {self.sequence[:self.max_print_length]}'
        if self.family: string = f'{self.family} {string}' 
        return string + '...' if len(self) > self.max_print_length else string
