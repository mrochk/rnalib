import torch
from torch import Tensor
from typing import Optional

from rnalib.sequence import Sequence
from rnalib.constants import SEQUENCE_MAX_PRINT_LENGTH

def is_valid_bpp(bpp: Tensor) -> bool:
    if bpp.ndim != 2: return False # is a matrix
    if bpp.shape[0] != bpp.shape[1]: return False # is square 
    if not torch.allclose(bpp.T, bpp): return False # is symmetric
    if not (torch.sum(bpp, dim=0).float() <= torch.ones_like(bpp[0], dtype=torch.float)).all():
        return False # is doubly stochastic
    return True

def dotbracket_to_bpp(dotbracket: str) -> Tensor:
    '''dot-bracket notation to symmetric (L, L) binary base-pair matrix (torch.bool)'''

    closers = {")": "(", "]": "[", "}": "{", ">": "<"}
    closers.update({chr(c + 32): chr(c) for c in range(ord("A"), ord("Z") + 1)})
    stacks = {opener: [] for opener in closers.values()}

    pairs = []
    for i, ch in enumerate(dotbracket):
        if ch in stacks: stacks[ch].append(i)
        elif ch in closers:
            stack = stacks[closers[ch]]
            assert stack, f'unmatched {ch} at position {i}'
            pairs.append((stack.pop(), i))

    for opener, stack in stacks.items():
        assert not stack, f'unmatched {opener} at position {stack}'

    L = len(dotbracket)
    bpp = torch.zeros((L, L), dtype=torch.bool)
    if pairs:
        i, j = torch.tensor(pairs, dtype=torch.long).T
        bpp[i, j] = bpp[j, i] = 1
    return bpp

class Structure:
    sequence: Sequence
    bpp: Tensor

    def __init__(self, bpp: Tensor, sequence: str, family: Optional[str] = None, name: Optional[str] = None):
        assert is_valid_bpp(bpp), 'invalid bpp provided'
        self.bpp = bpp
        self.sequence = Sequence(sequence, family, name)

    @classmethod
    def from_dotbracket(cls, dotbracket: str, sequence: str, family: Optional[str] = None, name: Optional[str] = None):
        bpp = dotbracket_to_bpp(dotbracket)
        assert is_valid_bpp(bpp)
        return cls(bpp, sequence, family, name)

    def __str__(self) -> str:
        if len(self.sequence) > SEQUENCE_MAX_PRINT_LENGTH:
            return f'Structure(family={self.sequence.family}, name={self.sequence.name}, size=({self.bpp.shape[0]}x{self.bpp.shape[1]}), dtype={self.bpp.dtype}, seq={self.sequence[:SEQUENCE_MAX_PRINT_LENGTH]}...)'
        return f'Structure(family={self.sequence.family}, name={self.sequence.name}, size=({self.bpp.shape[0]}x{self.bpp.shape[1]}), dtype={self.bpp.dtype}, seq={self.sequence[:SEQUENCE_MAX_PRINT_LENGTH]})'
