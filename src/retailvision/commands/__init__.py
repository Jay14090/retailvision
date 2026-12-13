"""Implementations of the `retailvision` subcommands, one module per command family.

`retailvision/cli.py` owns the argument parser and nothing else; each module here
holds the code a subcommand runs and the printing it does. Split out of `cli.py`
once it passed a thousand lines, with no change in behaviour.
"""
