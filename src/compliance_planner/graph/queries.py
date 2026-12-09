SCHEMA_QUERIES: tuple[str, ...] = (
    "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
    "CREATE CONSTRAINT clause_id_unique IF NOT EXISTS FOR (c:Clause) REQUIRE c.clause_id IS UNIQUE",
    "CREATE INDEX clause_doc_page IF NOT EXISTS FOR (c:Clause) ON (c.doc_id, c.page)",
    "CREATE FULLTEXT INDEX clause_fts IF NOT EXISTS FOR (c:Clause) ON EACH [c.section_ref, c.text]",
)


def vector_index_query(dimensions: int) -> str:
    dims = int(dimensions)
    return (
        "CREATE VECTOR INDEX clause_vec IF NOT EXISTS "
        "FOR (c:Clause) ON c.embedding "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dims}, `vector.similarity_function`: 'cosine'}}}}"
    )


AWAIT_INDEXES = "CALL db.awaitIndexes(60)"

GET_DOC_HASHES = "MATCH (d:Document) RETURN d.doc_id AS doc_id, d.sha256 AS sha256"

GET_ALL_DOCUMENTS = """
MATCH (d:Document)
RETURN d.doc_id AS doc_id,
       d.filename AS filename,
       d.title AS title,
       d.issuer AS issuer,
       d.circular_no AS circular_no,
       d.regulation_id AS regulation_id,
       d.issued_date AS issued_date,
       d.effective_date AS effective_date,
       d.status AS status
ORDER BY d.doc_id
"""

DELETE_STALE_DOCUMENTS = """
MATCH (d:Document)
WHERE NOT d.doc_id IN $active_doc_ids
OPTIONAL MATCH (d)-[:HAS_CLAUSE]->(c:Clause)
DETACH DELETE c, d
"""

DELETE_DOCUMENT_CLAUSES = """
MATCH (d:Document {doc_id: $doc_id})-[:HAS_CLAUSE]->(c:Clause)
DETACH DELETE c
"""

UPSERT_DOCUMENT = """
MERGE (d:Document {doc_id: $doc_id})
SET d.filename = $filename,
    d.title = $title,
    d.sha256 = $sha256,
    d.issuer = $issuer,
    d.circular_no = $circular_no,
    d.regulation_id = $regulation_id,
    d.issued_date = $issued_date,
    d.effective_date = $effective_date,
    d.status = $status,
    d.page_count = $page_count
"""

UPDATE_DOC_STATUS = """
UNWIND $updates AS row
MATCH (d:Document {doc_id: row.doc_id})
SET d.status = row.status
"""

UPSERT_CLAUSES = """
MATCH (d:Document {doc_id: $doc_id})
UNWIND $clauses AS row
MERGE (c:Clause {clause_id: row.clause_id})
SET c.doc_id = row.doc_id,
    c.page = row.page,
    c.seq = row.seq,
    c.section_ref = row.section_ref,
    c.text = row.text,
    c.tables_json = row.tables_json,
    c.ocr_patches = row.ocr_patches,
    c.is_toc = row.is_toc,
    c.is_deleted = row.is_deleted
FOREACH (_ IN CASE WHEN row.embedding IS NOT NULL THEN [1] ELSE [] END |
    SET c.embedding = row.embedding
)
MERGE (d)-[:HAS_CLAUSE]->(c)
"""

CREATE_NEXT_CLAUSES = """
UNWIND $pairs AS pair
MATCH (a:Clause {clause_id: pair.src_id})
MATCH (b:Clause {clause_id: pair.dst_id})
MERGE (a)-[:NEXT_CLAUSE]->(b)
"""

CLEAR_CITES_CIRCULAR = """
MATCH (d:Document {doc_id: $doc_id})-[:HAS_CLAUSE]->(c:Clause)-[r:CITES_CIRCULAR]->()
DELETE r
"""

CREATE_CITES_CIRCULAR = """
UNWIND $refs AS ref
MATCH (c:Clause {clause_id: ref.clause_id})
MATCH (d:Document {doc_id: ref.target_doc})
MERGE (c)-[:CITES_CIRCULAR {circular_no: ref.circular_no}]->(d)
"""

CLEAR_AUTHORITY_EDGES = """
MATCH ()-[r:SUPERSEDES|AMENDS_IN_PART|CONSOLIDATES|SUBORDINATE_TO|IMPLEMENTS]->()
DELETE r
"""

CLEAR_OVERRIDE_EDGES = """
MATCH ()-[r:OVERRIDES_CLAUSE|MAPS_TO_CLAUSE]->()
DELETE r
"""

DOC_EDGE_QUERIES: dict[str, str] = {
    "SUPERSEDES": """
        UNWIND $rows AS row
        MATCH (s:Document {doc_id: row.src_doc}), (t:Document {doc_id: row.dst_doc})
        MERGE (s)-[r:SUPERSEDES {scope: row.scope}]->(t)
        SET r.effective_date = row.effective_date, r.note = row.note
    """,
    "AMENDS_IN_PART": """
        UNWIND $rows AS row
        MATCH (s:Document {doc_id: row.src_doc}), (t:Document {doc_id: row.dst_doc})
        MERGE (s)-[r:AMENDS_IN_PART {scope: row.scope}]->(t)
        SET r.effective_date = row.effective_date, r.note = row.note
    """,
    "CONSOLIDATES": """
        UNWIND $rows AS row
        MATCH (s:Document {doc_id: row.src_doc}), (t:Document {doc_id: row.dst_doc})
        MERGE (s)-[r:CONSOLIDATES {scope: row.scope}]->(t)
        SET r.effective_date = row.effective_date, r.note = row.note
    """,
    "SUBORDINATE_TO": """
        UNWIND $rows AS row
        MATCH (s:Document {doc_id: row.src_doc}), (t:Document {doc_id: row.dst_doc})
        MERGE (s)-[r:SUBORDINATE_TO {scope: row.scope}]->(t)
        SET r.effective_date = row.effective_date, r.note = row.note
    """,
    "IMPLEMENTS": """
        UNWIND $rows AS row
        MATCH (s:Document {doc_id: row.src_doc}), (t:Document {doc_id: row.dst_doc})
        MERGE (s)-[r:IMPLEMENTS {scope: row.scope}]->(t)
        SET r.effective_date = row.effective_date, r.note = row.note
    """,
}

CLAUSE_OVERRIDE_QUERIES: dict[str, str] = {
    "OVERRIDES_CLAUSE": """
        UNWIND $rows AS row
        MATCH (s:Clause {clause_id: row.src_clause_id})
        MATCH (t:Clause {clause_id: row.dst_clause_id})
        MERGE (s)-[r:OVERRIDES_CLAUSE {scope: row.scope}]->(t)
        SET r.effective_date = row.effective_date, r.note = row.note
    """,
    "MAPS_TO_CLAUSE": """
        UNWIND $rows AS row
        MATCH (s:Clause {clause_id: row.src_clause_id})
        MATCH (t:Clause {clause_id: row.dst_clause_id})
        MERGE (s)-[r:MAPS_TO_CLAUSE {scope: row.scope}]->(t)
        SET r.effective_date = row.effective_date, r.note = row.note
    """,
}

GET_AMENDING_DOC_PAIRS = """
MATCH (src:Document)-[r:AMENDS_IN_PART|CONSOLIDATES]->(dst:Document)
WHERE src.status <> 'superseded' AND dst.status <> 'superseded'
RETURN DISTINCT src.doc_id AS src_doc,
       src.effective_date AS effective_date,
       dst.doc_id AS dst_doc
"""

GET_DOC_ACTIVE_CLAUSES = """
MATCH (d:Document {doc_id: $doc_id})-[:HAS_CLAUSE]->(c:Clause)
WHERE NOT c.is_deleted AND NOT c.is_toc
RETURN c.clause_id AS clause_id,
       c.page AS page,
       c.section_ref AS section_ref,
       c.text AS text,
       c.embedding AS embedding
ORDER BY c.page, c.seq
"""

SEARCH_IN_DOC = """
CALL db.index.fulltext.queryNodes('clause_fts', $search_query) YIELD node AS c, score
WHERE c.doc_id = $doc_id AND NOT c.is_deleted AND NOT c.is_toc
RETURN c.clause_id AS clause_id, c.page AS page, c.section_ref AS section_ref, c.text AS text, score AS score
ORDER BY score DESC
LIMIT $limit
"""

VECTOR_SEARCH_IN_DOC = """
MATCH (d:Document {doc_id: $doc_id})-[:HAS_CLAUSE]->(c:Clause)
WHERE NOT c.is_deleted AND NOT c.is_toc AND c.embedding IS NOT NULL
WITH c, vector.similarity.cosine(c.embedding, $embedding) AS score
RETURN c.clause_id AS clause_id,
       c.page AS page,
       c.section_ref AS section_ref,
       c.text AS text,
       score AS score
ORDER BY score DESC
LIMIT $limit
"""

FULLTEXT_SEARCH = """
CALL db.index.fulltext.queryNodes('clause_fts', $search_query) YIELD node AS c, score
MATCH (d:Document)-[:HAS_CLAUSE]->(c)
WHERE NOT c.is_deleted
  AND ($include_toc OR NOT c.is_toc)
  AND ($include_superseded OR d.status <> 'superseded')
RETURN c.clause_id AS clause_id,
       c.doc_id AS doc_id,
       d.filename AS filename,
       d.status AS status,
       c.page AS page,
       c.section_ref AS section_ref,
       c.text AS text,
       score AS score
ORDER BY score DESC
LIMIT $limit
"""

VECTOR_SEARCH = """
CALL db.index.vector.queryNodes('clause_vec', $top_k, $embedding) YIELD node AS c, score
MATCH (d:Document)-[:HAS_CLAUSE]->(c)
WHERE NOT c.is_deleted
  AND ($include_toc OR NOT c.is_toc)
  AND ($include_superseded OR d.status <> 'superseded')
RETURN c.clause_id AS clause_id,
       c.doc_id AS doc_id,
       d.filename AS filename,
       d.status AS status,
       c.page AS page,
       c.section_ref AS section_ref,
       c.text AS text,
       score AS score
ORDER BY score DESC
LIMIT $limit
"""

EXPAND_OVERRIDES = """
UNWIND $seed_ids AS sid
MATCH (seed:Clause {clause_id: sid})
OPTIONAL MATCH (active:Clause)-[r1:OVERRIDES_CLAUSE]->(seed)
OPTIONAL MATCH (seedDoc:Document {doc_id: seed.doc_id})<-[r2:AMENDS_IN_PART|SUPERSEDES]-(activeDoc:Document)
OPTIONAL MATCH (activeDoc)-[:HAS_CLAUSE]->(docClause:Clause)-[:OVERRIDES_CLAUSE]->()
WITH collect(DISTINCT {c: active, rel: type(r1)}) + collect(DISTINCT {c: docClause, rel: type(r2)}) AS candidates
UNWIND candidates AS item
WITH item.c AS c, item.rel AS rel
WHERE c IS NOT NULL AND NOT c.is_deleted AND NOT c.is_toc
MATCH (d:Document)-[:HAS_CLAUSE]->(c)
WHERE d.status <> 'superseded'
RETURN DISTINCT c.clause_id AS clause_id,
       c.doc_id AS doc_id,
       d.filename AS filename,
       d.status AS status,
       c.page AS page,
       c.section_ref AS section_ref,
       c.text AS text,
       rel AS rel_type
LIMIT 6
"""

AUTHORITY_LINEAGE = """
MATCH (start:Document {doc_id: $doc_id})-[rels:SUPERSEDES|AMENDS_IN_PART|CONSOLIDATES|SUBORDINATE_TO|IMPLEMENTS*1..3]-(other:Document)
UNWIND rels AS r
RETURN DISTINCT startNode(r).doc_id AS src_doc,
       endNode(r).doc_id AS dst_doc,
       type(r) AS edge_type,
       r.scope AS scope,
       r.note AS note
"""

STATS_QUERY = """
CALL () {
    MATCH (d:Document) RETURN count(d) AS documents
}
CALL () {
    MATCH (c:Clause)
    RETURN count(CASE WHEN NOT c.is_deleted AND NOT c.is_toc THEN 1 END) AS active_clauses,
           count(CASE WHEN c.is_deleted THEN 1 END) AS deleted_pages,
           count(CASE WHEN c.is_toc THEN 1 END) AS toc_clauses,
           coalesce(sum(c.ocr_patches), 0) AS ocr_patches
}
CALL () {
    MATCH ()-[r]->() RETURN count(r) AS relationships
}
RETURN documents, active_clauses, deleted_pages, toc_clauses, ocr_patches, relationships
"""
