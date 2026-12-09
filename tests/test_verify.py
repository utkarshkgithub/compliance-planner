from compliance_planner.verify import match_quote

SOURCE = (
    "Algos developed by tech-savvy retail investors themselves, using\n"
    "programming knowledge, shall also be registered with the Exchange,\n"
    "through their broker, only if they cross the specified order per second threshold."
)


def test_exact_quote_across_line_breaks_and_case() -> None:
    span = match_quote("shall also be registered with the exchange, through their broker", SOURCE)
    assert span == "shall also be registered with the Exchange, through their broker"


def test_curly_quotes_and_trailing_punctuation_are_tolerated() -> None:
    src = "the Algo Provider shall act as its ‘agent’ while using the API."
    assert match_quote("the Algo Provider shall act as its 'agent'.", src) is not None


def test_small_extraction_noise_is_tolerated_and_span_is_verbatim() -> None:
    span = match_quote("only if they cross the specifed order per second threshold", SOURCE)
    assert span is not None and span in " ".join(SOURCE.split())


def test_invented_quote_is_rejected() -> None:
    assert match_quote("algo providers must hold a net worth of Rs 50 crore", SOURCE) is None


def test_too_short_quote_is_rejected() -> None:
    assert match_quote("broker", SOURCE) is None
