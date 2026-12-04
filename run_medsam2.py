"""Run MedSAM2 with the installed CPU or GPU profile."""
import argparse

from utils.release_profile import Profile, add_io_options, execute
from utils.windows import add_window_argument

PROFILE = Profile("medsam2", ".venv-sam", "infer_medsam2.py", "MedSAM2-RECIST/")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_io_options(parser)
    add_window_argument(parser)
    return execute(PROFILE, parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
