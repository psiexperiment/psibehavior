from palettable.cartocolors.qualitative import Safe_10

from psibehavior.paradigms.colors import COLORS, pick_color


def test_colors_are_palettable_safe():
    assert COLORS == Safe_10.hex_colors


def test_pick_color_starts_again_after_the_last():
    n = len(COLORS)
    assert [pick_color(i) for i in range(n)] == COLORS
    assert pick_color(n) == COLORS[0]
    assert pick_color(n + 2) == COLORS[2]
