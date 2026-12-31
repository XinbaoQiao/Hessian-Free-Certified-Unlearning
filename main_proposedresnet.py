"""Run HF for a preselected batch of ResNet deletions."""
from main_proposed import run
from utils.options import args_parser


if __name__ == "__main__":
    run(args_parser(), selected_only=True)
