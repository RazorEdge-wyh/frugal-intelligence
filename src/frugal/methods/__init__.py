"""External scaffolding methods."""

from .base import Environment, Method, MethodContext, PublicTask
from .cot_external import ExternalCoT
from .direct import DirectStrong, DirectWeak
from .distillation import (
    AdaptiveJudgeDistill, HybridDistill, OfflineDistill,
    OnlineTeacherVerify, ToolOracleDistill,
)
from .exo import EXO, EXOCompressed
from .learned_router import BudgetedRouter, LearnedRouter
from .prompt_program import PromptProgram
from .rag import RAG
from .routing import ConfidenceCascade
from .skills import SkillRouted
from .tools import ToolAugmented
from .verification import AdaptiveVerification

METHODS: dict[str, type[Method]] = {
    "direct_weak": DirectWeak,
    "direct_strong": DirectStrong,
    "prompt_program": PromptProgram,
    "external_cot": ExternalCoT,
    "tools": ToolAugmented,
    "skills": SkillRouted,
    "rag": RAG,
    "verification": AdaptiveVerification,
    "cascade": ConfidenceCascade,
    "exo": EXO,
    "exo_compressed": EXOCompressed,
    "learned_router": LearnedRouter,
    "budgeted_router": BudgetedRouter,
    "offline_distill": OfflineDistill,
    "online_teacher_verify": OnlineTeacherVerify,
    "hybrid_distill": HybridDistill,
    "tool_oracle_distill": ToolOracleDistill,
    "adaptive_judge_distill": AdaptiveJudgeDistill,
}

__all__ = [
    "Environment", "Method", "MethodContext", "PublicTask", "METHODS",
    "DirectWeak", "DirectStrong", "PromptProgram", "ExternalCoT",
    "ToolAugmented", "SkillRouted", "RAG", "AdaptiveVerification",
    "ConfidenceCascade", "EXO", "EXOCompressed", "LearnedRouter", "BudgetedRouter",
    "OfflineDistill", "OnlineTeacherVerify", "HybridDistill",
    "ToolOracleDistill", "AdaptiveJudgeDistill",
]
