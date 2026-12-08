import RNA
import numpy as np
import torch
from torch import Tensor
from typing import Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Arc

from rnalib.sequence import Sequence
from rnalib.constants import *

def is_valid_bpp(bpp: Tensor) -> bool:
    if bpp.ndim != 2: return False # is a matrix
    if bpp.shape[0] != bpp.shape[1]: return False # is square 
    if not torch.allclose(bpp.T, bpp): return False # is symmetric
    if not (torch.sum(bpp, dim=0).float() <= torch.ones_like(bpp[0], dtype=torch.float)).all():
        return False # is doubly sub-stochastic
    return True

def dotbracket_to_bpp(dotbracket: str) -> Tensor:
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

def bpp_to_pairs(bpp: Tensor, th: float = 0.5) -> list[tuple[int, int]]:
    probs = torch.triu(bpp.float(), diagonal=1)
    i, j = torch.nonzero(probs > th, as_tuple=True)
    order = torch.argsort(probs[i, j], descending=True)

    used, pairs = set(), []
    for a, b in zip(i[order].tolist(), j[order].tolist()):
        if a in used or b in used: continue
        used.update((a, b))
        pairs.append((a, b))
    return sorted(pairs)

def pairs_to_levels(pairs: list[tuple[int, int]]) -> list[int]:
    def crosses(p, q):
        (i, j), (k, l) = p, q
        return i < k < j < l or k < i < l < j

    levels: list[list[tuple[int, int]]] = []
    out = []
    for pair in pairs:
        for level, members in enumerate(levels):
            if not any(crosses(pair, other) for other in members): break
        else:
            level = len(levels)
            levels.append([])
        levels[level].append(pair)
        out.append(level)
    return out

def pairs_to_squiggle_coords(pairs: list[tuple[int, int]], L: int) -> Tensor:
    chars = ['.'] * L
    for i, j in pairs: chars[i], chars[j] = '(', ')'
    coords = RNA.naview_xy_coordinates(''.join(chars))
    return torch.tensor([(c.X, c.Y) for c in coords[:L]], dtype=torch.float) # ViennaRNA returns L + 1 points

def bpp_to_dotbracket(bpp: Tensor, th: float = 0.5) -> str:
    pairs = bpp_to_pairs(bpp, th)
    levels = pairs_to_levels(pairs)
    assert max(levels, default=0) < len(BRACKETS), 'too many pseudoknot levels for dot-bracket notation'
    chars = ['.'] * bpp.shape[0]
    for (i, j), level in zip(pairs, levels): chars[i], chars[j] = BRACKETS[level]
    return ''.join(chars)

class Structure:
    sequence: Sequence
    bpp: Tensor

    def __init__(self, bpp: Tensor, sequence: str, family: Optional[str] = None, name: Optional[str] = None):
        assert is_valid_bpp(bpp), 'invalid bpp provided'
        self.bpp = bpp
        self.sequence = Sequence(sequence, family, name)

    def __getattr__(self, name):
        match name:
            case 'family' | 'name': return getattr(self.sequence, name)
            case _: return super().__getattribute__(name)

    @classmethod
    def from_bpp(cls, bpp: Tensor, sequence: str, family: Optional[str] = None, name: Optional[str] = None):
        return cls(bpp, sequence, family, name)

    @classmethod
    def from_dotbracket(cls, dotbracket: str, sequence: str, family: Optional[str] = None, name: Optional[str] = None):
        bpp = dotbracket_to_bpp(dotbracket)
        return cls(bpp, sequence, family, name)

    def to_pairs(self, th: float = 0.5) -> list[Tuple[int, int]]: return bpp_to_pairs(self.bpp, th)

    def to_dotbracket(self, th: float = 0.5) -> str: return bpp_to_dotbracket(self.bpp, th)

    def __str__(self) -> str:
        if len(self.sequence) > SEQUENCE_MAX_PRINT_LENGTH:
            return f'Structure(family={self.sequence.family}, name={self.sequence.name}, size=({self.bpp.shape[0]}x{self.bpp.shape[1]}), dtype={self.bpp.dtype}, seq={self.sequence[:SEQUENCE_MAX_PRINT_LENGTH]}...)'
        return f'Structure(family={self.sequence.family}, name={self.sequence.name}, size=({self.bpp.shape[0]}x{self.bpp.shape[1]}), dtype={self.bpp.dtype}, seq={self.sequence[:SEQUENCE_MAX_PRINT_LENGTH]})'

    def is_probabilistic(self) -> bool:
        return self.bpp.is_floating_point() and not ((self.bpp == 0) | (self.bpp == 1)).all().item()

    def confidence(self, th: float = 0.5) -> Tensor:
        probs = self.bpp.float()
        conf = 1 - probs.sum(dim=1)
        for i, j in self.to_pairs(th): conf[i] = conf[j] = probs[i, j]
        return conf.clamp(0, 1)

    # plotting ##########################################################################################

    def plot_matrix(self, ax: Optional[Axes] = None, **kwargs) -> Axes:
        if ax is None: ax = plt.gca()
        if 'cmap' not in kwargs: ax.matshow(self.bpp.float().numpy(force=True), cmap='Blues', **kwargs)
        else: ax.matshow(self.bpp.float().numpy(force=True), **kwargs)
        return ax

    def plot_squiggle(self, ax: Optional[Axes] = None, th: float = 0.5) -> Axes:
        if ax is None: ax = plt.gca()
        n = len(self.sequence)
        pairs = self.to_pairs(th)
        levels = pairs_to_levels(pairs)
        nested = [p for p, level in zip(pairs, levels) if level == 0]
        knots = [p for p, level in zip(pairs, levels) if level > 0]
        xy = pairs_to_squiggle_coords(nested, n).numpy()
        bpp = self.bpp.float().numpy(force=True)

        ax.set_facecolor(BG_COLOR)
        ax.plot(xy[:, 0], xy[:, 1], color=LINE_COLOR, lw=0.3, zorder=1)  # backbone
        for i, j in nested: ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=BOND_COLOR, lw=0.4, alpha=float(bpp[i, j]), zorder=1)
        for i, j in knots: ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=PSEUDOKNOT_COLOR, lw=0.4, linestyle='--', alpha=float(bpp[i, j]), zorder=1)
        size = max(0.3, 300 / max(n, 1))
        if self.is_probabilistic():
            confidence = (1 - bpp.sum(axis=1)).clip(0, 1)  # unpaired probability
            for i, j in pairs: confidence[i] = confidence[j] = bpp[i, j]
            ax.scatter(xy[:, 0], xy[:, 1], c=confidence, cmap=CONFIDENCE_CMAP, vmin=0, vmax=1, s=size, linewidths=0, zorder=2)
        else: ax.scatter(xy[:, 0], xy[:, 1], color=BASE_COLOR, s=size, linewidths=0, zorder=2)
        ax.set_aspect('equal', adjustable='datalim')  # square box like the matrices; drawing centered inside
        ax.set_box_aspect(1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)  # not axis('off'): keeps any y-label
        return ax

    def plot_arc(self, ax: Optional[Axes] = None, th: float = 0.5, **kwargs) -> Axes:

        if ax is None: ax = plt.gca()
        L = len(self.sequence)
        pairs = self.to_pairs(th)
        levels = pairs_to_levels(pairs)
        probs = self.bpp.float()
        kwargs.setdefault('linewidth', 1.0)

        max_span = 1
        for (i, j), level in zip(pairs, levels):
            span = j - i
            max_span = max(max_span, span)
            above = level == 0
            ax.add_patch(
                Arc(((i + j) / 2, 0),
                    width=span, height=span,
                    theta1=0 if above else 180, theta2=180 if above else 360,
                    **{'color': 'black' if above else 'tab:red', 'alpha': probs[i, j].item(), **kwargs},
                ),
            )

        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_xlim(-1, L)
        has_pk = any(level > 0 for level in levels)
        ax.set_ylim(-max_span / 2 * 1.05 if has_pk else -max_span * 0.05, max_span / 2 * 1.05)

        ax.set_yticks([])
        ax.tick_params(axis='x', length=0)
        for spine in ax.spines.values(): spine.set(visible=True, color='black', linewidth=0.8)
        return ax
