from typing import Iterable
from datasets import load_dataset
from torch.utils.data import Dataset 

from rnalib.structure import Structure

class StructureDataset(Dataset):
    def __init__(self, structures: Iterable[Structure]):
        self.structures = list(structures)
    def __getitem__(self, index): return self.structures[index]
    def __len__(self): return len(self.structures)

def load_bpRNAnew():
    dataset = load_dataset('multimolecule/bprna-new')['test']
    make_structure = lambda row: Structure.from_dotbracket(
        row['secondary_structure'], row['sequence'], name=row['id'])
    return StructureDataset(map(make_structure, dataset))

def load_ArchiveII():
    dataset = load_dataset('multimolecule/archiveii')['test']
    make_structure = lambda row: Structure.from_dotbracket(
        row['secondary_structure'], row['sequence'],
        family=row['family'], name=row['id'])
    return StructureDataset(map(make_structure, dataset))

def load_RivasTrainSetA():
    dataset = load_dataset('multimolecule/rivas-a')['train']
    make_structure = lambda row: Structure.from_dotbracket(
        row['secondary_structure'], row['sequence'])
    return StructureDataset(map(make_structure, dataset))

def load_RivasTestSetA():
    dataset = load_dataset('multimolecule/rivas-a')['test']
    make_structure = lambda row: Structure.from_dotbracket(
        row['secondary_structure'], row['sequence'])
    return StructureDataset(map(make_structure, dataset))

def load_RivasTrainSetB():
    dataset = load_dataset('multimolecule/rivas-b')['train']
    make_structure = lambda row: Structure.from_dotbracket(
        row['secondary_structure'], row['sequence'])
    return StructureDataset(map(make_structure, dataset))

def load_RivasTestSetB():
    dataset = load_dataset('multimolecule/rivas-b')['test']
    make_structure = lambda row: Structure.from_dotbracket(
        row['secondary_structure'], row['sequence'])
    return StructureDataset(map(make_structure, dataset))
