import random

from rnalib.sequence import Sequence
from rnalib.structure import Structure
from rnalib.datasets import load_RivasTestSetA

import seaborn as sns
import matplotlib.pyplot as plt

def main():
    structures = load_RivasTestSetA()

    fig, axes = plt.subplots(3, 1, figsize=(4, 10))

    structure: Structure = random.choice(structures)

    structure.plot_squiggle(ax=axes[0])
    structure.plot_arc(ax=axes[1])
    structure.plot_matrix(ax=axes[2])

    axes[0].set_yticks([])
    axes[0].set_xticks([])
    axes[1].set_yticks([])
    axes[1].set_xticks([])
    axes[2].set_yticks([])
    axes[2].set_xticks([])

    plt.suptitle(structure.name)
    plt.tight_layout()
    plt.savefig('test.png', dpi=400)
