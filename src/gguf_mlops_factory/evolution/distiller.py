from datetime import UTC, datetime
from pathlib import Path

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.fs import atomic_write_text, validate_slug
from gguf_mlops_factory.core.logging import logger


def distill_lesson_to_agents(
    rule_title: str,
    rule_body: str,
    auto_promote: bool = False,
) -> Path:
    """Record a distilled lesson as a pending hypothesis unless explicitly promoted.

    Unvalidated single-run regressions should not silently mutate AGENTS.md.
    """
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    if auto_promote:
        target_file = settings.GGUF_FACTORY_ROOT / "AGENTS.md"
        header = "# AGENTS.md\n"
        entry = f"\n### Regra Destilada ({timestamp}): {rule_title}\n- {rule_body.strip()}\n"
        event_name = "distilled_to_agents_md"
    else:
        settings.evals_dir.mkdir(parents=True, exist_ok=True)
        target_file = settings.evals_dir / "pending_rules.md"
        header = "# Pending Operational Rules (Awaiting Validation)\n"
        entry = (
            f"\n### [PENDING REVIEW] ({timestamp}): {rule_title}\n"
            f"- {rule_body.strip()}\n"
        )
        event_name = "distilled_to_pending_rules"

    existing = target_file.read_text(encoding="utf-8") if target_file.exists() else header
    if rule_title not in existing:
        atomic_write_text(target_file, existing.rstrip() + "\n" + entry)
        logger.info(event_name, rule_title=rule_title, target=str(target_file))

    return target_file


def distill_skill_module(skill_slug: str, description: str, instructions: str) -> Path:
    safe_slug = validate_slug(skill_slug, label="skill_slug")
    skill_dir = settings.GGUF_FACTORY_ROOT / ".github" / "skills" / safe_slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"

    content = (
        f"---\n"
        f"name: {safe_slug}\n"
        f"description: {description.strip()}\n"
        f"---\n\n"
        f"# {safe_slug}\n\n"
        f"{instructions.strip()}\n"
    )
    atomic_write_text(skill_file, content)
    logger.info("distilled_skill_module", skill_slug=safe_slug, path=str(skill_file))
    return skill_file