"""Structured document creation (DOC-004..006): a two-stage model where the
LLM only ever produces a structured spec and a deterministic renderer
turns it into the final file -- the LLM never manipulates DOCX/PPTX/PDF
internals directly (SRS §6.5's explicit design note)."""
