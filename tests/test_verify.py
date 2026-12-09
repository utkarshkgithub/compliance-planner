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


def test_ellipsis_shortened_quote_is_accepted_and_rebuilt_from_source() -> None:
    span = match_quote("Algos developed by tech-savvy retail investors... shall also be registered with the Exchange...", SOURCE)
    assert span == "Algos developed by tech-savvy retail investors … shall also be registered with the Exchange"


def test_ellipsis_parts_must_all_exist_and_be_in_order() -> None:
    assert match_quote("shall also be registered … net worth of Rs 50 crore", SOURCE) is None
    assert match_quote("only if they cross the specified … Algos developed by tech-savvy", SOURCE) is None


def test_near_verbatim_quote_inside_a_long_chunk() -> None:
    long_src = ("Unrelated preamble about the exchange and brokers. " * 20) + (
        "1. Brokers may also create and offer various algorithms to their clients. Each algorithm created by\n"
        "the broker will be registered with the exchange, and an exchange-specific algorithm ID will be\nobtained."
    )
    quote = (
        "Broker may also create and offer various algorithms to their clients. Each algorithm created by the "
        "broker will be registered with the exchange, and an exchange-specific algorithm ID will be obtained."
    )
    span = match_quote(quote, long_src)
    assert span is not None and "exchange-specific algorithm ID" in span and "preamble" not in span
