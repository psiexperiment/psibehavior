'''
Plot colors for psibehavior's paradigms: palettable's colorblind-safe
qualitative sequence (CARTOColors Safe), used in order wherever several
signals or groups share a plot.
'''
from palettable.cartocolors.qualitative import Safe_10


#: The colors, in order, as hex strings.
COLORS = Safe_10.hex_colors


def pick_color(i):
    '''
    The `i`th color of the sequence, starting again after the last one.
    '''
    return COLORS[i % len(COLORS)]
