import argparse
import builtins
import logging
import math
import os
import sys

from .mpi import verbose

in_github_actions = os.getenv("GITHUB_ACTIONS") == "true"
in_gpu_benchmark = os.getenv("FIRM3D_GPU_BENCHMARK") == "1"

# file-name and result-key suffixes the GPU examples use for each precision
PRECISION_SUFFIX = {"double": "dbl", "single": "flt"}


def gpu_example_precisions(description, compare=False):
    r"""
    The precisions a GPU example traces in, from its ``--precision`` argument.

    Args:
        description: The example's one-line description, for ``--help``.
        compare: Whether the example compares the two precisions. If so,
            ``--precision`` takes ``both`` (the default, which traces in double
            and then in single), ``double`` or ``single``; otherwise ``double``
            (the default) or ``single``.

    Returns:
        The precisions to trace in, in order: a list of ``"double"`` and/or
        ``"single"``.

    The Metal backend (Apple GPUs) has no float64, so on it any choice that
    includes double precision ends the example with a usage error that asks for
    ``--precision single``, before any field is built.
    """
    choices = ("both", "double", "single") if compare else ("double", "single")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--precision",
        choices=choices,
        default=choices[0],
        help=f"precision to trace in (default: {choices[0]}); the Metal backend "
        "(Apple GPUs) has no float64 and needs single",
    )
    args = parser.parse_args()
    precisions = ["double", "single"] if args.precision == "both" else [args.precision]
    # imported here so that importing this module never loads the extension
    from firm3d.catapult.utils import on_metal

    if "double" in precisions and on_metal():
        parser.error(
            f"--precision {args.precision} includes double precision, which the "
            "Metal backend (Apple GPUs, no float64) cannot trace in; pass "
            "--precision single"
        )
    return precisions


def print(*args, **kwargs):
    r"""
    Overloaded print function to force flushing of stdout.
    All procs prints to stdout.
    """
    builtins.print(*args, **kwargs, flush=True, file=sys.stdout)


def proc0_print(*args, **kwargs):
    r"""
    Overloaded print function to force flushing of stdout.
    Only proc0 prints to stdout.
    """
    if verbose:
        builtins.print(*args, **kwargs, flush=True, file=sys.stdout)


def setup_logging(filename):
    r"""
    Setup logging to redirect output to a file while maintaining console output.

    This function configures Python's logging system to write all output to both
    the specified file and the console. It also redirects the built-in print()
    function to use logging, ensuring that all print statements are captured.

    Args:
        filename (str): The path to the log file where output will be written.
                       The file will be opened in append mode.

    Example:
        >>> from firm3d.util.functions import setup_logging
        >>> setup_logging("my_output.log")
        >>> print("This will go to both console and file")
        >>> proc0_print("This will also be captured")
    """
    # Configure logging to write to both file and console
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(filename, mode="a"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,  # Override any existing logging configuration
    )

    # Redirect the built-in print function to use logging
    original_print = builtins.print

    def logged_print(*args, **kwargs):
        # Convert all arguments to strings and join them
        message = " ".join(map(str, args))
        logging.info(message)
        # Also call the original print to maintain console output
        # Handle potential conflict with flush parameter
        if "flush" in kwargs:
            # If flush is already specified, don't add it again
            original_print(*args, **kwargs)
        else:
            # Add flush=True if not already specified
            original_print(*args, **kwargs, flush=True)

    builtins.print = logged_print


def sigmav(T):
    r"""
    Approximate the D-T fusion reactivity <sigma v> as a function of ion
    temperature, using the fitting formula from Bosch & Hale (1992), reduced
    to its leading-order (Gamow-peak) behavior.

    Args:
        T : Ion temperature in keV.

    Returns:
        sigmav : Approximate fusion reactivity (up to an overall constant),
                 or 0 if T <= 0.
    """
    if T > 0:
        return T ** (-2 / 3) * math.exp(-19.94 * T ** (-1 / 3))
    return 0
