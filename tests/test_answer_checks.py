"""Checks run on a drafted answer: the registered/empanelled-with check and the open-question filter."""

from compliance_planner.index import Chunk
from compliance_planner.pipeline import fix_registration_parties
from compliance_planner.schemas import Citation, NotAllowed, OpenQuestion, PlanResponse, PlanStep, Usage

DOC = "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf"
PAGE = Chunk("01:p3:c0", DOC, 3, "p3", "Any algo provider shall require to be empaneled with Exchanges in a manner as stipulated. "
             "Brokers shall deal with empaneled algo providers only.")


def _pages(doc, page):
    return [PAGE] if (doc, page) == (DOC, 3) else []


def _resp(step: str) -> PlanResponse:
    cit = [Citation(document=DOC, page=3, quote="Brokers shall deal with empaneled algo providers only.")]
    return PlanResponse(
        plan=[PlanStep(step=step, why="w", citations=cit)],
        not_allowed=[NotAllowed(what="Acting without empanelment with the broker.", alternative="Get empanelled.", citations=cit)],
        open_questions=[OpenQuestion(question="q", why_unclear="w")],
        usage=Usage(),
    )


def test_a_party_the_cited_page_contradicts_is_corrected_and_the_page_sentence_quoted() -> None:
    r, dropped = _resp("The provider must be empanelled as an algo provider with the broker."), []
    fix_registration_parties(r, _pages, dropped)
    assert r.plan[0].step == "The provider must be empanelled as an algo provider with the exchange."
    assert r.plan[0].citations[-1].quote.endswith("empaneled with Exchanges")
    assert r.not_allowed[0].what == "Acting without empanelment with the exchange."
    assert [d["kind"] for d in dropped] == ["party_corrected", "party_corrected"]


def test_a_party_the_cited_page_agrees_with_or_does_not_mention_is_left_alone() -> None:
    agrees, dropped = _resp("The provider must be empanelled with the exchange."), []
    agrees.not_allowed = []
    fix_registration_parties(agrees, _pages, dropped)
    assert agrees.plan[0].step == "The provider must be empanelled with the exchange." and dropped == []

    silent = _resp("The broker must register its API with SEBI.")
    silent.not_allowed = []
    silent.plan[0].citations = [Citation(document=DOC, page=9, quote="x")]  # a page that names nobody
    fix_registration_parties(silent, _pages, dropped)
    assert silent.plan[0].step == "The broker must register its API with SEBI." and dropped == []
