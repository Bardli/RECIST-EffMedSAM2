"""Run nnInteractive (box, points and scribble) with the installed CPU or GPU profile."""
import argparse

from utils.release_profile import Profile, add_io_options, execute

PROFILE = Profile("nninteractive", ".venv-nn", "infer_nninteractive.py", "nninteractive_hf_models/")


def main(argv=None):
    # Edit these startup defaults here, or override them on the command line.
    input_dir = None     # None: use the profile's data/inputs/ folder
    output_root = None   # None: use runs/ in the repository
    prompt_mode = None   # None: all three; or "box", "3pt_25", "line"

    parser = argparse.ArgumentParser(description=__doc__)
    add_io_options(parser, input_dir=input_dir, output_root=output_root)
    parser.add_argument("--prompt-mode", choices=("box", "3pt_25", "line"), default=prompt_mode,
                        help=f"Select one RECIST prompt (default: {prompt_mode or 'all three modes'}).")
    return execute(PROFILE, parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
