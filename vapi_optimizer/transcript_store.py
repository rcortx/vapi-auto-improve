"""Transcript storage with descriptive filenames.

Saves conversation transcripts, VAPI analysis, and Anthropic analysis
to local JSON files for review, comparison, and reproducibility.

Filename format:
    v{version}_{type}_{scenario}_{summary}_{timestamp}.json
    e.g. v0_baseline_warm-lead-qualification_run1_2026-02-25T14-30-00.json
    e.g. v1_candidate0_improve-objection-handling_manual_2026-02-25T14-35-00.json
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from vapi_optimizer.agent_config import TranscriptAnalysis


def _slugify(text: str, max_len: int = 40) -> str:
    """Convert text to a filesystem-safe slug."""
    slug = text.lower().strip()
    slug = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug = re.sub(r"[\s_]+", "-", slug)
    slug = slug[:max_len].rstrip("-")
    return slug or "unknown"


class TranscriptStore:
    """Manages local transcript storage."""

    def __init__(self, base_dir: str = "transcripts"):
        self.base_dir = Path(base_dir)

    def _agent_dir(self, agent_name: str) -> Path:
        d = self.base_dir / agent_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_transcript(
        self,
        agent_name: str,
        version: int,
        transcript_type: str,
        scenario_name: str,
        transcript: str,
        run_number: int = 1,
        improvement_summary: str = "",
        vapi_analysis: Optional[dict] = None,
        anthropic_analysis: Optional[TranscriptAnalysis] = None,
        call_id: Optional[str] = None,
        eval_run_id: Optional[str] = None,
        agent_config_snapshot: Optional[dict] = None,
        is_manual: bool = False,
    ) -> Path:
        """Save a transcript with descriptive filename.

        Args:
            agent_name: Agent identifier (e.g. "sdr_agent")
            version: Config version number
            transcript_type: "baseline", "candidate0", "candidate1", etc.
            scenario_name: Test scenario name
            transcript: Raw transcript text
            run_number: Run number for repeated scenarios
            improvement_summary: 2-3 word summary of target improvement
            vapi_analysis: VAPI analysis dict (summary, structured_data, etc.)
            anthropic_analysis: Anthropic TranscriptAnalysis object
            call_id: VAPI call ID
            eval_run_id: VAPI eval run ID
            agent_config_snapshot: Snapshot of agent config at time of call
            is_manual: Whether this was a manual (voice/mic) conversation

        Returns:
            Path to the saved transcript file.
        """
        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y-%m-%dT%H-%M-%S")

        # Build filename parts
        parts = [f"v{version}", _slugify(transcript_type)]
        parts.append(_slugify(scenario_name))

        if improvement_summary:
            parts.append(_slugify(improvement_summary))

        parts.append(f"run{run_number}")

        if is_manual:
            parts.append("manual")

        parts.append(timestamp)
        filename = "_".join(parts) + ".json"

        # Build the transcript document
        doc = {
            "agent_name": agent_name,
            "version": version,
            "transcript_type": transcript_type,
            "scenario_name": scenario_name,
            "run_number": run_number,
            "is_manual": is_manual,
            "timestamp": now.isoformat(),
            "improvement_summary": improvement_summary,
            "call_id": call_id,
            "eval_run_id": eval_run_id,
            "transcript": transcript,
            "vapi_analysis": vapi_analysis,
            "anthropic_analysis": (
                anthropic_analysis.model_dump() if anthropic_analysis else None
            ),
            "agent_config_snapshot": agent_config_snapshot,
        }

        filepath = self._agent_dir(agent_name) / filename
        filepath.write_text(json.dumps(doc, indent=2, default=str))
        return filepath

    def load_transcript(self, filepath: str | Path) -> dict:
        """Load a transcript document from file."""
        return json.loads(Path(filepath).read_text())

    def list_transcripts(
        self,
        agent_name: str,
        version: Optional[int] = None,
        scenario_name: Optional[str] = None,
    ) -> list[Path]:
        """List transcript files, optionally filtered."""
        agent_dir = self._agent_dir(agent_name)
        files = sorted(agent_dir.glob("*.json"))

        if version is not None:
            prefix = f"v{version}_"
            files = [f for f in files if f.name.startswith(prefix)]

        if scenario_name:
            slug = _slugify(scenario_name)
            files = [f for f in files if slug in f.name]

        return files

    def get_transcripts_for_version(
        self, agent_name: str, version: int
    ) -> list[dict]:
        """Load all transcripts for a specific version."""
        files = self.list_transcripts(agent_name, version=version)
        return [self.load_transcript(f) for f in files]
