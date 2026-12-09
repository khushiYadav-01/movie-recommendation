"""Errors raised by the recommenders."""


class RecommenderError(Exception):
    """Base class for recommender errors."""


class NotFittedError(RecommenderError):
    """A model was used before ``fit`` was called."""


class MovieNotFoundError(RecommenderError, KeyError):
    """A movie id or title is not in the dataset."""

    def __init__(self, message: str, suggestions: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.suggestions = suggestions or []

    def __str__(self) -> str:
        return self.message


class UserNotFoundError(RecommenderError, KeyError):
    """A user id is not in the ratings."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "Unknown user"
