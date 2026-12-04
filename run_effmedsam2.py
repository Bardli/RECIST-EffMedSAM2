"""Run EffMedSAM2 Tiny with the installed CPU or GPU profile."""
import argparse

from utils.release_profile import Profile, add_io_options, execute
from utils.windows import add_window_argument

PROFILE = Profile("tiny", ".venv-sam", "infer_effmedsam2.py", "RECIST-EffTiny-m8/")


def main(argv=None):
    # Edit these startup defaults here, or override them on the command line.
    input_dir = None     # None: use the profile's data/inputs/ folder
    output_root = None   # None: use runs/ in the repository
    window = "soft_tissue"  # soft_tissue, lung, bone, or windowed

    parser = argparse.ArgumentParser(description=__doc__)
    add_io_options(parser, input_dir=input_dir, output_root=output_root)
    add_window_argument(parser, default=window)
    return execute(PROFILE, parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
