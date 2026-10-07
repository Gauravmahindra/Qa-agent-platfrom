from __future__ import annotations

from functools import lru_cache

from qa_platform.agent.factory import SKILLS
from qa_platform.core.settings import get_settings
from qa_platform.evaluation.paths import DATASETS
from qa_platform.knowledge.factory import get_store
from qa_platform.knowledge.ingest import ingest
from qa_platform.learning.service import LearningService

REGRESSION_FILE = DATASETS / "feedback_regressions.jsonl"


@lru_cache(maxsize=1)
def get_learning_service() -> LearningService:
    s = get_settings()

    def reingest() -> None:
        ingest(get_store(), s.knowledge_dir, chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)

    return LearningService(
        knowledge_dir=s.knowledge_dir.resolve(),
        regression_file=REGRESSION_FILE,
        proposals_dir=s.proposals_dir.resolve(),
        reingest=reingest,
        skills=SKILLS,
    )
