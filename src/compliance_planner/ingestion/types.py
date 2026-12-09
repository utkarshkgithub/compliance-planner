from dataclasses import dataclass


@dataclass(frozen=True)
class PageExtraction:
    page: int  # 1-based page number in the source file
    text: str
    tables: list[list[list[str]]]
    ocr_patches: int
    is_toc: bool
    is_deleted: bool  # page whose content is entirely struck through


@dataclass(frozen=True)
class ClauseNode:
    clause_id: str
    doc_id: str
    page: int
    seq: int
    section_ref: str
    text: str
    tables_json: str
    ocr_patches: int
    is_toc: bool
    is_deleted: bool
