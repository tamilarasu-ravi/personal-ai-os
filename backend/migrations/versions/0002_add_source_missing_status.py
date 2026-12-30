"""Allow the source_missing document status."""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def _set_statuses(statuses: str) -> None:
    op.execute("ALTER TABLE documents DROP CONSTRAINT documents_status_check")
    op.execute(
        "ALTER TABLE documents ADD CONSTRAINT documents_status_check "
        f"CHECK (status IN ({statuses}))"
    )


def upgrade() -> None:
    """Widen the status check."""
    _set_statuses("'pending', 'processing', 'indexed', 'failed', 'source_missing'")


def downgrade() -> None:
    """Restore the old check; affected documents become failed."""
    op.execute(
        "UPDATE documents SET status = 'failed' WHERE status = 'source_missing'"
    )
    _set_statuses("'pending', 'processing', 'indexed', 'failed'")
