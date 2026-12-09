from concurrent.futures import ThreadPoolExecutor
import re

from compliance_planner.graph.repository import GraphRepository
from compliance_planner.llm import LLMClient, ModelConfig, extract_json_object
from compliance_planner.models.corpus import ClauseOverride

_LEGAL_MOD_RE = re.compile(
    r"(?:provided that|w\.e\.f\.|with effect from|shall not be mandatory|shall be read as|stands deleted|"
    r"substituted|inserted|omitted|revised|extended to|extension of timeline|proviso|exempt|"
    r"notwithstanding|supersed|override|criterion|criteria|minimum|mandatory)",
    re.IGNORECASE,
)

_BOILERPLATE_RE = re.compile(
    r"(?:disseminate the same on their website|available on our website|bring the provisions of this circular|"
    r"for any further clarifications|toll free no|issued in exercise of powers)",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = (
    "You compare two Indian securities regulatory clauses (Source from a newer/amending document, "
    "Target from an older/amended document). Decide ONLY if Source substantively overrides, amends, "
    "restricts, exempts, replaces, adds a binding requirement to, or maps a numbered Annexure/provision in Target. "
    "Ignore administrative boilerplate (dissemination on website, power under Section 11, generic references). "
    'Return ONLY JSON: {"relation": "OVERRIDES_CLAUSE" | "MAPS_TO_CLAUSE" | "NONE", '
    '"scope": "short_snake_case_topic", "note": "one concise sentence explaining the exact substantive change"}.'
)


class SemanticEdgeEnricher:
    def __init__(
        self,
        repository: GraphRepository,
        llm_client: LLMClient,
        model_cfg: ModelConfig,
    ) -> None:
        self._repo = repository
        self._llm = llm_client
        self._model = model_cfg

    def _is_substantive(self, text: str) -> bool:
        return len(text.strip()) >= 120 and not _BOILERPLATE_RE.search(text)

    def _match_target_clauses(self, target_doc: str, source_clause: dict, limit: int = 2) -> list[dict]:
        emb = source_clause.get("embedding")
        if emb:
            return self._repo.vector_search_in_doc(target_doc, emb, limit=limit)
        return self._repo.search_in_doc(target_doc, source_clause["text"][:500], limit=limit)

    def _select_candidate_pairs(self, per_doc_pair: int = 5, max_total: int = 80) -> list[tuple[dict, dict, str]]:
        doc_pairs = self._repo.get_amending_doc_pairs()
        grouped: list[list[tuple[dict, dict, str]]] = []
        seen_pairs: set[tuple[str, str]] = set()
        clause_cache: dict[str, list[dict]] = {}

        for pair in doc_pairs:
            src_doc = pair["src_doc"]
            dst_doc = pair["dst_doc"]
            eff = pair.get("effective_date", "")
            src_clauses = clause_cache.setdefault(src_doc, self._repo.get_doc_active_clauses(src_doc))
            dst_clauses = clause_cache.setdefault(dst_doc, self._repo.get_doc_active_clauses(dst_doc))
            if not src_clauses or not dst_clauses:
                continue

            pair_bucket: list[tuple[dict, dict, str]] = []
            flagged_src = sorted(
                (c for c in src_clauses if self._is_substantive(c["text"]) and _LEGAL_MOD_RE.search(c["text"])),
                key=lambda c: len(_LEGAL_MOD_RE.findall(c["text"])),
                reverse=True,
            )
            flagged_dst = sorted(
                (c for c in dst_clauses if self._is_substantive(c["text"]) and _LEGAL_MOD_RE.search(c["text"])),
                key=lambda c: len(_LEGAL_MOD_RE.findall(c["text"])),
                reverse=True,
            )

            if len(src_clauses) <= 18:
                pool = flagged_src or [c for c in src_clauses if self._is_substantive(c["text"])]
                for sc in pool:
                    for dc in self._match_target_clauses(dst_doc, sc, limit=2):
                        if not self._is_substantive(dc["text"]):
                            continue
                        key = (sc["clause_id"], dc["clause_id"])
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            pair_bucket.append((sc, dc, eff))
            elif len(dst_clauses) <= 18:
                pool = flagged_dst or [c for c in dst_clauses if self._is_substantive(c["text"])]
                for dc in pool:
                    for sc in self._match_target_clauses(src_doc, dc, limit=2):
                        if not self._is_substantive(sc["text"]):
                            continue
                        key = (sc["clause_id"], dc["clause_id"])
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            pair_bucket.append((sc, dc, eff))
            else:
                for sc in flagged_src[:10]:
                    for dc in self._match_target_clauses(dst_doc, sc, limit=2):
                        if not self._is_substantive(dc["text"]):
                            continue
                        key = (sc["clause_id"], dc["clause_id"])
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            pair_bucket.append((sc, dc, eff))

            if pair_bucket:
                grouped.append(pair_bucket[:per_doc_pair])

        interleaved: list[tuple[dict, dict, str]] = []
        for idx in range(per_doc_pair):
            for bucket in grouped:
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
                    if len(interleaved) >= max_total:
                        return interleaved
        return interleaved

    def _classify_pair(self, item: tuple[dict, dict, str]) -> ClauseOverride | None:
        src_c, dst_c, eff = item
        user_prompt = (
            f"SOURCE ({src_c['clause_id']}):\n{src_c['text'][:1200]}\n\n"
            f"TARGET ({dst_c['clause_id']}):\n{dst_c['text'][:1200]}"
        )
        try:
            resp = self._llm.complete(self._model, _SYSTEM_PROMPT, user_prompt, max_tokens=220)
            parsed = extract_json_object(resp.text)
        except Exception:
            return None
        rel = str(parsed.get("relation", "NONE")).upper()
        if rel not in {"OVERRIDES_CLAUSE", "MAPS_TO_CLAUSE"}:
            return None
        return ClauseOverride(
            src_clause_id=src_c["clause_id"],
            dst_clause_id=dst_c["clause_id"],
            edge_type=rel,
            scope=str(parsed.get("scope", "semantic_update"))[:60],
            effective_date=eff,
            note=str(parsed.get("note", ""))[:300],
        )

    def enrich(self, max_pairs: int = 80) -> list[ClauseOverride]:
        candidates = self._select_candidate_pairs(max_total=max_pairs)
        if not candidates:
            return []

        with ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
            results = list(pool.map(self._classify_pair, candidates))

        overrides = [r for r in results if r is not None]
        if overrides:
            self._repo.sync_clause_overrides(overrides)
        return overrides
