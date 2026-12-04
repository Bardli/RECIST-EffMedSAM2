"""Run nnInteractive (box, points and scribble) with the installed CPU or GPU profile."""
import argparse

from utils.release_profile import Profile, add_io_options, execute

PROFILE = Profile("nninteractive", ".venv-nn", "infer_nninteractive.py", "nninteractive_hf_models/")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_io_options(parser)
    return execute(PROFILE, parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
