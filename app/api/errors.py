"""
Centralised error handling for MS1.

Defines ``ExtractionError`` — a custom exception that any layer can raise —
and the FastAPI exception handler that converts it into the standard
JSON error envelope.
"""

from fastapi import Request
from fastapi.responses import JSONResponse

from app.models.schemas import ErrorCode, ErrorDetail, ErrorResponse


class ExtractionError(Exception):
    """
    Raise this anywhere in the extraction pipeline to return a
    structured error response to the client.

    Parameters
    ----------
    code : ErrorCode
        One of the standard error codes.
    message : str
        Human-readable explanation.
    request_id : str
        The request ID to include in the response.
    status_code : int
        HTTP status code to return (default 400).
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        request_id: str = "",
        status_code: int = 400,
    ):
        self.code = code
        self.message = message
        self.request_id = request_id
        self.status_code = status_code
        super().__init__(message)


async def extraction_error_handler(
    request: Request, exc: ExtractionError
) -> JSONResponse:
    """FastAPI exception handler for ``ExtractionError``."""
    error_response = ErrorResponse(
        success=False,
        request_id=exc.request_id,
        error=ErrorDetail(code=exc.code, message=exc.message),
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.model_dump(),
    )
