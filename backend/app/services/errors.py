"""Errors whose messages are safe to show to the user."""


class IngestionError(Exception):
    """A file cannot be accepted or processed."""


class UnsupportedFileError(IngestionError):
    """The file type or content is not supported."""


class EmptyFileError(IngestionError):
    """The file has no content."""


class FileTooLargeError(IngestionError):
    """The file exceeds the size limit."""
