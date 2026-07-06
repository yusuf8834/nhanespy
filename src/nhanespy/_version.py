"""Version helpers for NHANESPy."""

__version__ = "0.1.0"


def get_version() -> str:
    """Return the installed NHANESPy version.

    Returns
    -------
    str
        The package version string.

    Examples
    --------
    >>> import nhanespy as nh
    >>> isinstance(nh.get_version(), str)
    True
    """

    return __version__
