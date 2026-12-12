import asyncio
import json
import pathlib

import numpy as np

from compliance_planner.index import Chunk
from compliance_planner.llm import LLMResponse, ModelConfig
from compliance_planner.llm.gateway import Gateway
from compliance_planner.pipeline import STEPS, Planner, chains_for_steps
from compliance_planner.precedence import load_manifest

MANIFEST = load_manifest(pathlib.Path(__file__).resolve().parents[1] / "documents" / "manifest.yaml")
CORRIGENDUM = "08_NSE_2025-09-19_Corrigendum.pdf"
CRITERIA = "06_NSE_2025-07-22_Annexure-2_Empanelment-Criteria.docx"
OLD_REGS = "13_SEBI_RA-Regulations_as-of-2025-11-25.pdf"

C_CRITERIA = Chunk("06:p1:c0", CRITERIA, 1, "p1", "Criteria related to ISO certification (New) - 27001:2022, CMM certification")
C_CORR = Chunk("08:p2:c0", CORRIGENDUM, 2, "4.1", "the empanelment will be a provisional empanelment subject to completion of the ISO certification within 3 months")
C_OLD = Chunk("13:p5:c0", OLD_REGS, 5, "p5", "old regulation text that must never be shown")


class FakeIndex:
    def __init__(self) -> None:
        self.allowed_seen: set[str] = set()

    def search(self, query, allowed_docs, k=8, pool=50):
        self.allowed_seen = allowed_docs
        return [c for c in (C_CRITERIA, C_CORR, C_OLD) if c.doc in allowed_docs]

    def embed_query(self, query):
        return np.zeros(3, dtype=np.float32)

    def nearest_in_doc(self, doc, query_vec, k=2):
        return [C_CORR] if doc == CORRIGENDUM else []


class FakeLLM:
    def __init__(self, replies: list[str], output_tokens: list[int] | None = None) -> None:
        self.replies = replies
        self.output_tokens = output_tokens or []
        self.prompts: list[str] = []

    async def complete(self, cfg, system, user, max_tokens=2048):
        self.prompts.append(user)
        out = self.output_tokens.pop(0) if self.output_tokens else 50
        return LLMResponse(self.replies.pop(0), 100, out, cfg.id, cfg.cost_usd(100, out), 5)


CFG = ModelConfig("fake", "openai", "http://x/v1", "", "m", 1.0, 2.0, 60, 100_000)


def _gateway(llm) -> Gateway:
    return Gateway({CFG.id: CFG}, {s: [CFG.id] for s in STEPS}, llm)


def _plan(replies: list[str]):
    llm = FakeLLM(replies)
    index = FakeIndex()
    planner = Planner(index, MANIFEST, _gateway(llm))  # type: ignore[arg-type]
    return asyncio.run(planner.run("An algo provider wants to get empanelled with NSE.", 1.0)), llm, index


def test_end_to_end_with_verification_and_precedence() -> None:
    draft = {
        "plan": [
            {
                "step": "Get ISO 27001 within 3 months of provisional empanelment",
                "why": "08 corrigendum revised the criteria in 06",
                "citations": [{"source": "S2", "quote": "provisional empanelment subject to completion of the ISO certification"}],
            },
            {
                "step": "Invented step",
                "why": "no support",
                "citations": [{"source": "S1", "quote": "net worth of fifty crore rupees is required"}],
            },
        ],
        "not_allowed": [],
        "open_questions": [{"question": "Fee?", "why_unclear": "not stated"}],
    }
    support = '{"results": [{"id": 1, "supported": true}]}'
    resolve = '{"results": [{"id": 1, "settled": false}]}'  # the fee question: no passage answers it
    result, llm, index = _plan(['{"queries": ["algo provider empanelment criteria"]}', json.dumps(draft), support, resolve])
    r = result.response

    # superseded document never reaches retrieval or the prompt
    assert OLD_REGS not in index.allowed_seen
    assert "old regulation text" not in llm.prompts[1]
    # the amending document's passage is shown with its precedence note
    assert "[S2] 08_NSE_2025-09-19_Corrigendum.pdf, page 2" in llm.prompts[1]
    assert "amended by 08_NSE_2025-09-19_Corrigendum.pdf" in llm.prompts[1]

    # system resolves document/page; invented claim is dropped
    assert [s.step for s in r.plan] == ["Get ISO 27001 within 3 months of provisional empanelment"]
    assert r.plan[0].citations[0].document == CORRIGENDUM and r.plan[0].citations[0].page == 2
    assert any(d.get("step") == "Invented step" for d in result.dropped)
    assert r.usage.cost_usd > 0
    assert r.usage.input_tokens == 400 and [m.step for m in r.usage.models] == ["decompose", "plan", "verify", "verify"]
    assert [q.question for q in r.open_questions] == ["Fee?"]
    assert "Relied on NSE circular NSE/INVG/70309 dated 2025-09-19, which amends" in r.plan[0].why


def test_invalid_json_gets_one_repair_attempt() -> None:
    result, llm, _ = _plan(['{"queries": ["q"]}', "not json", '{"plan": [], "not_allowed": [], "open_questions": []}'])
    assert len(llm.prompts) == 3
    assert "not valid JSON" in llm.prompts[2]
    assert result.response.plan == []
    # nothing left to stand behind -> the answer says so instead of returning empty lists
    assert result.response.open_questions[-1].question.startswith("Can a compliant plan")


def _draft(step: str, source: str, quote: str) -> str:
    return json.dumps(
        {"plan": [{"step": step, "why": "w", "citations": [{"source": source, "quote": quote}]}], "not_allowed": [], "open_questions": []}
    )


REJECT = '{"results": [{"id": 1, "supported": false}]}'
ISO_DRAFT = _draft("Get ISO 27001 within 3 months", "S2", "provisional empanelment subject to completion of the ISO certification")


def test_rejected_claim_without_support_is_dropped_not_shown_as_an_open_question() -> None:
    result, llm, _ = _plan(['{"queries": ["q"]}', ISO_DRAFT, REJECT])
    r = result.response
    assert r.plan == []
    assert "1. CLAIM: Get ISO 27001 within 3 months" in llm.prompts[2]
    assert [q.question for q in r.open_questions] == ["Can a compliant plan for this scenario be established from the documents?"]
    assert {"kind": "claim_rejected", "claim": "Get ISO 27001 within 3 months"} in result.dropped


def test_open_question_the_documents_answer_becomes_a_cited_step() -> None:
    draft = json.loads(ISO_DRAFT)
    draft["open_questions"] = [
        {"question": "Which ISO certification is required?", "why_unclear": "The sources name no standard."},
        {"question": "What is the empanelment fee?", "why_unclear": "The sources list criteria but state no fee."},
        {"question": "Blank reason?", "why_unclear": " "},
    ]
    resolve = json.dumps({"results": [
        {"id": 1, "settled": True, "subject": "ISO certification", "source": "P1", "quote": "ISO certification (New) - 27001:2022", "answer": "ISO 27001:2022 is required."},
        {"id": 2, "settled": False},
    ]})
    result, _, _ = _plan([
        '{"queries": ["q"]}',
        json.dumps(draft),
        '{"results": [{"id": 1, "supported": true}]}',
        resolve,
        '{"results": [{"id": 1, "supported": true}]}',
    ])
    r = result.response
    assert [s.step for s in r.plan] == ["Get ISO 27001 within 3 months", "ISO 27001:2022 is required."]
    assert r.plan[1].citations[0].document == CRITERIA
    assert [q.question for q in r.open_questions] == ["What is the empanelment fee?"]

    # If the settled synthesis fails support verification, the original open question stays open.
    result_rej, _, _ = _plan([
        '{"queries": ["q"]}',
        json.dumps(draft),
        '{"results": [{"id": 1, "supported": true}]}',
        resolve,
        '{"results": [{"id": 1, "supported": false}]}',
    ])
    assert [s.step for s in result_rej.response.plan] == ["Get ISO 27001 within 3 months"]
    assert {q.question for q in result_rej.response.open_questions} == {
        "Which ISO certification is required?",
        "What is the empanelment fee?",
    }
    assert {"kind": "question_settle_rejected", "question": "Which ISO certification is required?"} in result_rej.dropped


def test_real_quote_with_wrong_label_is_repaired() -> None:
    draft = _draft("Get ISO 27001 within 3 months", "S1", "provisional empanelment subject to completion of the ISO certification")
    result, _, _ = _plan(['{"queries": ["q"]}', draft, '{"results": [{"id": 1, "supported": true}]}'])
    (step,) = result.response.plan
    assert step.citations[0].document == CORRIGENDUM
    assert any(d["kind"] == "label_repaired" for d in result.dropped)


def test_repeated_scenario_is_served_from_cache_at_zero_cost() -> None:
    from compliance_planner.cache import ResponseCache

    draft = _draft("Get ISO 27001 within 3 months", "S2", "provisional empanelment subject to completion of the ISO certification")
    llm = FakeLLM(['{"queries": ["q"]}', draft, '{"results": [{"id": 1, "supported": true}]}'])
    planner = Planner(FakeIndex(), MANIFEST, _gateway(llm), cache=ResponseCache())  # type: ignore[arg-type]

    async def go():
        first = await planner.run("An algo provider wants to get empanelled with NSE.", 1.0)
        second = await planner.run("An algo provider wants to get  empanelled with NSE. ", 1.0)
        return first, second

    first, second = asyncio.run(go())
    assert len(llm.prompts) == 3  # the second request made no model call
    assert not first.cached and second.cached
    assert second.response.plan == first.response.plan
    assert second.response.usage.cost_usd == 0 and second.response.usage.models == []
    assert first.response.usage.cost_usd > 0  # the cached copy did not alter the original


def test_default_chains_use_primary_then_the_other_models_as_fallbacks() -> None:
    a, b, c = (ModelConfig(i, "openai", "http://x/v1", "", "m", 0, 0, 60, 1000) for i in "abc")
    assert chains_for_steps([a, b, c]) == {s: ["a", "b", "c"] for s in STEPS}
    assert chains_for_steps([a, b, c], "b")["plan"] == ["b", "a", "c"]


def test_selected_config_sets_model_and_fallbacks_per_step_and_accepts_guide_step_names() -> None:
    a, b = (ModelConfig(i, "openai", "http://x/v1", "", "m", 0, 0, 60, 1000) for i in "ab")
    selected = {"steps": {"understand": "a", "draft": "b", "verify": "a"}, "fallbacks": {"draft": ["a"]}}
    assert chains_for_steps([a, b], selected=selected) == {"decompose": ["a"], "plan": ["b", "a"], "verify": ["a"]}
    import pytest

    with pytest.raises(ValueError, match="not in models.yaml"):
        chains_for_steps([a, b], selected={"steps": {"decompose": "a", "plan": "zzz", "verify": "a"}})


def test_model_that_cannot_produce_json_falls_back_to_the_next_model() -> None:
    bad = ModelConfig("bad", "openai", "http://x/v1", "", "m", 0, 0, 60, 100_000)
    good = ModelConfig("good", "openai", "http://x/v1", "", "m", 0, 0, 60, 100_000)

    class ByModel:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.good_replies = ['{"queries": ["q"]}', '{"plan": [], "not_allowed": [], "open_questions": []}']

        async def complete(self, cfg, system, user, max_tokens=2048):
            self.calls.append(cfg.id)
            text = "" if cfg.id == "bad" else self.good_replies.pop(0)
            return LLMResponse(text, 10, 10, cfg.id, 0.0, 1)

    llm = ByModel()
    gateway = Gateway({"bad": bad, "good": good}, {s: ["bad", "good"] for s in STEPS}, llm)
    result = asyncio.run(Planner(FakeIndex(), MANIFEST, gateway).run("An algo provider wants to get empanelled with NSE.", 1.0))
    # decompose: bad twice (first try + repair), then good; plan: same again.
    assert llm.calls == ["bad", "bad", "good", "bad", "bad", "good"]
    assert [m.model for m in result.response.usage.models] == ["bad", "bad", "good", "bad", "bad", "good"]


def test_empty_sources_skips_plan_call_and_as_of_date_hides_future_amendments() -> None:
    past_manifest = load_manifest(pathlib.Path(__file__).resolve().parents[1] / "documents" / "manifest.yaml", as_of_date="2025-08-01")
    assert Planner(FakeIndex(), past_manifest, _gateway(FakeLLM([]))).config_fingerprint != Planner(  # type: ignore[arg-type]
        FakeIndex(), MANIFEST, _gateway(FakeLLM([]))
    ).config_fingerprint

    class EmptyIndex(FakeIndex):
        def search(self, query, allowed_docs, k=8, pool=50):
            self.allowed_seen = allowed_docs
            return []

    llm = FakeLLM(['{"queries": ["q"]}'])
    res = asyncio.run(Planner(EmptyIndex(), past_manifest, _gateway(llm)).run("Some future rule question.", 1.0))  # type: ignore[arg-type]
    assert len(llm.prompts) == 1  # decompose only; plan skipped when zero sources retrieved
    assert res.response.open_questions[0].question.startswith("Can a compliant plan")
    assert CORRIGENDUM not in EmptyIndex().search("q", {d for d in past_manifest.docs if past_manifest.in_force(d)})


def test_selected_config_for_another_model_set_falls_back_to_configured_models(tmp_path, caplog):
    from compliance_planner.service import resolve_chains

    a, b = (ModelConfig(i, "openai", "http://x/v1", "", "m", 0, 0, 60, 1000) for i in "ab")
    sel = tmp_path / "selected.yaml"
    sel.write_text("steps: {understand: theirs, draft: theirs, verify: theirs}\n")
    with caplog.at_level("WARNING"):
        chains = resolve_chains([a, b], None, sel)
    assert chains == {s: ["a", "b"] for s in STEPS}
    assert "re-run" in caplog.text


def test_quote_from_the_second_page_of_a_joined_passage_cites_that_page() -> None:
    text = "1. Orders at a speed exceeding the Threshold Order Per Second\ni.e. 10 OPS must be registered."
    joined = Chunk("03:p3:c1", CRITERIA, 3, "C", text, page_starts=((text.index("i.e."), 4),))

    class OneChunkIndex(FakeIndex):
        def search(self, query, allowed_docs, k=8, pool=50):
            return [joined]

    draft = _draft("Register above 10 OPS", "S1", "i.e. 10 OPS must be registered")
    llm = FakeLLM(['{"queries": ["q"]}', draft, '{"results": [{"id": 1, "supported": true}]}'])
    planner = Planner(OneChunkIndex(), MANIFEST, _gateway(llm))  # type: ignore[arg-type]
    result = asyncio.run(planner.run("A broker wants clients to run algos via API.", 1.0))
    (step,) = result.response.plan
    assert step.citations[0].page == 4
    assert f"[S1] {CRITERIA}, pages 3-4" in llm.prompts[1]


def test_retrieve_fuses_rankings_across_queries_within_a_text_budget(monkeypatch) -> None:
    import compliance_planner.pipeline as P

    a, b, c = (Chunk(f"x:p1:c{i}", CRITERIA, 1, "s", t * 10) for i, t in enumerate("abc"))

    class RankedIndex(FakeIndex):
        def search(self, query, allowed_docs, k=8, pool=50):
            return {"scenario": [a, b, c], "q1": [c, b], "q2": [c, b]}[query]

    planner = Planner(RankedIndex(), MANIFEST, _gateway(FakeLLM([])))  # type: ignore[arg-type]
    assert [x.id for x in planner.retrieve(["scenario", "q1", "q2"])] == ["x:p1:c2", "x:p1:c1", "x:p1:c0"]
    monkeypatch.setattr(P, "SOURCE_CHAR_BUDGET", 20)
    assert [x.id for x in planner.retrieve(["scenario", "q1", "q2"])] == ["x:p1:c2", "x:p1:c1"]


def test_label_repair_prefers_non_uncertain_source_when_multiple_match() -> None:
    uncertain_doc = "16_SEBI_2026-06_Trading-Software-and-2FA.pdf"
    shared_quote = "Orders above the threshold require registration."
    c_uncertain = Chunk("16:p1:c0", uncertain_doc, 1, "s", shared_quote)
    c_certain = Chunk("06:p1:c0", CRITERIA, 1, "s", shared_quote)

    class TwoMatchIndex(FakeIndex):
        def search(self, query, allowed_docs, k=8, pool=50):
            return [c_uncertain, c_certain]

    draft = _draft("Register above threshold", "S9", shared_quote)
    llm = FakeLLM(['{"queries": ["q"]}', draft, '{"results": [{"id": 1, "supported": true}]}'])
    planner = Planner(TwoMatchIndex(), MANIFEST, _gateway(llm))  # type: ignore[arg-type]
    result = asyncio.run(planner.run("Test label repair.", 1.0))
    (step,) = result.response.plan
    assert step.citations[0].document == CRITERIA
    assert {"kind": "label_repaired", "source": "S9", "to": "06:p1:c0"} in result.dropped


def test_section_heading_is_shown_in_draft_and_support_headers() -> None:
    chunk = Chunk("11:p55:c1", CRITERIA, 55, "12", "Vendor charge is Rs 10 lakhs.", heading="Section 12: Empanelment of Vendors")

    class HeadingIndex(FakeIndex):
        def search(self, query, allowed_docs, k=8, pool=50):
            return [chunk]

    draft = _draft("Vendor pays fee", "S1", "Vendor charge is Rs 10 lakhs.")
    llm = FakeLLM(['{"queries": ["q"]}', draft, '{"results": [{"id": 1, "supported": true}]}'])
    planner = Planner(HeadingIndex(), MANIFEST, _gateway(llm))  # type: ignore[arg-type]
    asyncio.run(planner.run("Check heading header.", 1.0))
    assert "section: Section 12: Empanelment of Vendors" in llm.prompts[1]
    assert "section: Section 12: Empanelment of Vendors" in llm.prompts[2]


def test_open_question_settles_only_when_the_passage_names_its_subject() -> None:
    from compliance_planner.pipeline import _passage_names_subject

    tops = "The Threshold Order Per Second (TOPS) is initially set at not exceeding 10 orders per second."
    assert _passage_names_subject("TOPS limit", "What is the TOPS limit for registration?", tops)
    definition = "Tech-savvy retail investors are those who develop their own algos using programming knowledge."
    assert not _passage_names_subject("AI chatbot", "Does code written with an AI chatbot count as developing one's own algo?", definition)
    assert not _passage_names_subject("fee", "What is the empanelment fee?", tops)  # passage does not name it
    assert not _passage_names_subject("copy trading", "Is this allowed?", tops)  # subject not from the question
    assert not _passage_names_subject("", "Anything?", tops)



def test_answer_cut_off_at_the_length_limit_is_retried_with_a_request_to_shorten() -> None:
    replies = ['{"queries": ["q"]}', '{"plan": [{"step": "a", "why": "w", "citations": [', '{"plan": [], "not_allowed": [], "open_questions": []}']
    llm = FakeLLM(replies, output_tokens=[50, 8192, 50])
    planner = Planner(FakeIndex(), MANIFEST, _gateway(llm))  # type: ignore[arg-type]
    asyncio.run(planner.run("A broker wants clients to run algos via API.", 1.0))
    assert "cut off at the length limit" in llm.prompts[2]


def test_support_check_sees_the_party_and_related_passages_and_rewrites_a_wrong_party_claim() -> None:
    rule = Chunk("03:p2:c0", CRITERIA, 2, "A", "Clients must provide the broker with a static IP address mapped to their API key.")
    faq = Chunk("09:p3:c0", CRITERIA, 3, "FAQ", "Client static IP is required only in case of tech-savvy investors using the API.")

    class TwoChunkIndex(FakeIndex):
        def search(self, query, allowed_docs, k=8, pool=50):
            return [rule, faq]

    draft = json.dumps({
        "plan": [{"step": "Each app user must provide a static IP", "why": "w", "applies_to": "end users of the vendor app",
                  "citations": [{"source": "S1", "quote": "Clients must provide the broker with a static IP address"}]}],
        "not_allowed": [], "open_questions": []})
    verdict = '{"results": [{"id": 1, "supported": false, "revised_claim": "The static IP is required only from tech-savvy investors using the API"}]}'
    llm = FakeLLM(['{"queries": ["q"]}', draft, verdict])
    planner = Planner(TwoChunkIndex(), MANIFEST, _gateway(llm))  # type: ignore[arg-type]
    result = asyncio.run(planner.run("A fintech app places orders for its users through a broker.", 1.0))

    support_prompt = llm.prompts[2]
    assert "APPLIES TO: end users of the vendor app" in support_prompt
    assert "OTHER PASSAGES:" in support_prompt and "only in case of tech savvy investors" in support_prompt
    (step,) = result.response.plan
    assert step.step.startswith("The static IP is required only from tech-savvy")
    assert step.citations[0].quote.startswith("Clients must provide")
    assert any(d["kind"] == "claim_rewritten" for d in result.dropped)
    assert "applies_to" not in result.response.model_dump_json()
