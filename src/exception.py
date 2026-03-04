import sys
from typing import Any


class FraudDetectionException(Exception):
    """
    Custom exception class for the fraud detection project.

    Wraps the original exception and captures system information for easier debugging.
    """

    def __init__(self, message: str, original_exception: Exception | None = None) -> None:
        super().__init__(message)
        self.original_exception = original_exception
        _, _, exc_tb = sys.exc_info()
        self.file_name: str | None = None
        self.line_number: int | None = None

        if exc_tb is not None:
            self.file_name = exc_tb.tb_frame.f_code.co_filename
            self.line_number = exc_tb.tb_lineno

    def __str__(self) -> str:
        base = super().__str__()
        if self.file_name is not None and self.line_number is not None:
            return f"{base} (file={self.file_name}, line={self.line_number})"
        return base


def wrap_exception(message: str, error: Exception) -> FraudDetectionException:
    """
    Helper to wrap any exception into a FraudDetectionException.
    """
    if isinstance(error, FraudDetectionException):
        return error
    return FraudDetectionException(message=message, original_exception=error)

