from rnalib.sequence import Sequence
from rnalib.structure import Structure
from rnalib.datasets import load_RivasTestSetB

def main() -> None:
    dataset = load_RivasTestSetB()
    print(dataset[0])
