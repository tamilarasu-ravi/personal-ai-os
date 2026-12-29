"""Create the documents and document_chunks tables."""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the extension, tables and indexes."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
        CREATE TABLE documents (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            filename TEXT NOT NULL,
            content_hash CHAR(64) NOT NULL UNIQUE,
            mime_type TEXT NOT NULL,
            file_size BIGINT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'processing', 'indexed', 'failed')),
            error_message TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    op.execute("""
        CREATE TABLE document_chunks (
            id BIGSERIAL PRIMARY KEY,
            document_id UUID NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            page_number INTEGER,
            section_title TEXT,
            start_offset INTEGER,
            end_offset INTEGER,
            embedding VECTOR(384) NOT NULL,
            search_vector TSVECTOR
                GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
            UNIQUE (document_id, chunk_index)
        )
    """)
    op.execute(
        "CREATE INDEX ix_chunks_embedding ON document_chunks "
        "USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute(
        "CREATE INDEX ix_chunks_search ON document_chunks USING gin (search_vector)"
    )


def downgrade() -> None:
    """Drop both tables."""
    op.execute("DROP TABLE document_chunks")
    op.execute("DROP TABLE documents")
