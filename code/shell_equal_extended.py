"""Warm shell equal-weight fit with an extended Newton iteration budget."""

from shell_equal_polar import main


if __name__ == "__main__":
    main(iteration_cap=900, script="code/shell_equal_extended.py")
