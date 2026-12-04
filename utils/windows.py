"""Public CLI presets. Named tuples keep width (WW) and level (WL) unambiguous."""
from typing import NamedTuple


class CTWindow(NamedTuple):
    width: int
    level: int


WINDOWS = {
    "soft_tissue": CTWindow(width=400, level=40),
    "lung": CTWindow(width=1500, level=-600),
    "bone": CTWindow(width=1800, level=400),
}
DEFAULT_WINDOW = "soft_tissue"
WINDOW_OPTIONS = (*WINDOWS, "windowed")


def add_window_argument(parser, *, default=DEFAULT_WINDOW):
    parser.add_argument("--window", choices=WINDOW_OPTIONS, default=default,
                        help="One preset per input folder. Use windowed for already-windowed SAM inputs."
                             + (f" Default: {default}." if default is not None else ""))
