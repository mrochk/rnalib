import matplotlib.pyplot as plt

Alphabet = {'A', 'C', 'G', 'U', 'N', 'R', 'Y', 'W', 'S', 'M', 'K', 'B', 'D', 'H', 'V', 'X', 'C', 'T'}

SEQUENCE_MAX_PRINT_LENGTH: int = 20

BRACKETS = [("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")] + [(chr(c), chr(c + 32)) for c in range(ord("A"), ord("Z") + 1)]

BG_COLOR = 'white'
LINE_COLOR = '#808080'
BOND_COLOR = 'black'
BASE_COLOR = 'tab:blue'
CONFIDENCE_CMAP = plt.get_cmap('RdYlGn')
PSEUDOKNOT_COLOR = 'tab:red'