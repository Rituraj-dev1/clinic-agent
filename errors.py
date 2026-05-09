class AgentError(Exception):
    pass


class IntentClassificationError(AgentError):

    def __init__(self, raw_response: str, message: str = ""):
        self.raw_response = raw_response
        super().__init__(message or f"Failed to classify intent from: {raw_response!r}")


class ExtractionError(AgentError):

    def __init__(self, raw_response: str = "", message: str = ""):
        self.raw_response = raw_response
        super().__init__(message or f"Failed to extract booking details: {raw_response!r}")
