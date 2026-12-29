"""Erros de negócio. As interfaces os traduzem para HTTP ou código de saída."""


class DomainError(Exception):
    """Base de todos os erros esperados da aplicação."""


class InvalidPriceSeriesError(DomainError):
    """A série de preços viola alguma invariante."""


class InsufficientHistoryError(DomainError):
    """Não há pregões suficientes para a operação solicitada."""


class MarketDataUnavailableError(DomainError):
    """A fonte de cotações não respondeu ou respondeu sem dados."""


class ModelNotFoundError(DomainError):
    """O modelo solicitado não existe no registro."""
