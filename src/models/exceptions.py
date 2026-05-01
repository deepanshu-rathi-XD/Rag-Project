from fastapi import Request
from fastapi.responses import JSONResponse

class RagException(Exception):
    def __init__(self, type_: str, message: str):
        self.type = type_
        self.message = message

def rag_exception_handler(request: Request, exc: RagException):
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "type": exc.type,
                "message": exc.message
            }
        }
    )

# Common Errors
class InvalidApiKeyError(RagException):
    def __init__(self, message="API key is invalid"):
        super().__init__(type_="INVALID_API_KEY", message=message)

class RateLimitedError(RagException):
    def __init__(self, message="Rate limited"):
        super().__init__(type_="RATE_LIMITED", message=message)

class ProviderUnavailableError(RagException):
    def __init__(self, message="Provider unavailable"):
        super().__init__(type_="PROVIDER_UNAVAILABLE", message=message)
