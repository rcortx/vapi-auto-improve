"""Version management for agent configurations.

Handles loading, saving, merging, and versioning of agent configs.
Each business agent has its own directory under agents_config/ with
versioned snapshots and metadata tracking scores/changes.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from vapi_optimizer.agent_config import (
    AnalysisPlanConfig,
    BusinessAgentConfig,
    EvalConfig,
    VapiAgentConfig,
    VersionMetadata,
)


class ConfigManager:
    """Manages agent config versions on the local filesystem.

    Directory layout per agent:
        agents_config/{agent_name}/
            business_config.json    # Current/baseline business config
            vapi_config.json        # Current/baseline VAPI config
            eval_config.json        # Evaluation criteria and iteration params
            versions/
                v0/
                    business_config.json
                    vapi_config.json
                    metadata.json
                v1/ ...
    """

    def __init__(self, base_dir: str = "agents_config", eval_config_name: str = "eval_config.json"):
        self.base_dir = Path(base_dir)
        self.eval_config_name = eval_config_name

    def _agent_dir(self, agent_name: str) -> Path:
        return self.base_dir / agent_name

    def _versions_dir(self, agent_name: str) -> Path:
        return self._agent_dir(agent_name) / "versions"

    def _version_dir(self, agent_name: str, version: int) -> Path:
        return self._versions_dir(agent_name) / f"v{version}"

    # ----------------------------------------------------------------
    # Loading
    # ----------------------------------------------------------------

    def load_baseline(
        self, agent_name: str
    ) -> tuple[BusinessAgentConfig, VapiAgentConfig, EvalConfig]:
        """Load the baseline (root-level) configs for an agent."""
        agent_dir = self._agent_dir(agent_name)
        business = BusinessAgentConfig.model_validate_json(
            (agent_dir / "business_config.json").read_text()
        )
        vapi = VapiAgentConfig.model_validate_json(
            (agent_dir / "vapi_config.json").read_text()
        )
        eval_cfg = EvalConfig.model_validate_json(
            (agent_dir / self.eval_config_name).read_text()
        )
        return business, vapi, eval_cfg

    def load_version(
        self, agent_name: str, version: int
    ) -> tuple[BusinessAgentConfig, VapiAgentConfig, VersionMetadata]:
        """Load a specific version's business config, vapi config, and metadata."""
        vdir = self._version_dir(agent_name, version)
        if not vdir.exists():
            raise FileNotFoundError(f"Version {version} not found for {agent_name}")

        business = BusinessAgentConfig.model_validate_json(
            (vdir / "business_config.json").read_text()
        )
        vapi = VapiAgentConfig.model_validate_json(
            (vdir / "vapi_config.json").read_text()
        )
        metadata = VersionMetadata.model_validate_json(
            (vdir / "metadata.json").read_text()
        )
        return business, vapi, metadata

    def load_latest(
        self, agent_name: str
    ) -> tuple[BusinessAgentConfig, VapiAgentConfig, EvalConfig, int]:
        """Load the latest version of an agent's configs.

        Returns (business_config, vapi_config, eval_config, version_number).
        If no versions exist, returns baseline configs with version -1.
        """
        eval_cfg = EvalConfig.model_validate_json(
            (self._agent_dir(agent_name) / self.eval_config_name).read_text()
        )

        latest_version = self.get_latest_version(agent_name)
        if latest_version < 0:
            business, vapi, _ = self.load_baseline(agent_name)
            return business, vapi, eval_cfg, -1

        business, vapi, _ = self.load_version(agent_name, latest_version)
        return business, vapi, eval_cfg, latest_version

    def get_latest_version(self, agent_name: str) -> int:
        """Get the highest version number, or -1 if no versions exist."""
        versions_dir = self._versions_dir(agent_name)
        if not versions_dir.exists():
            return -1

        versions = []
        for d in versions_dir.iterdir():
            if d.is_dir() and d.name.startswith("v") and (d / "metadata.json").exists():
                try:
                    versions.append(int(d.name[1:]))
                except ValueError:
                    continue
        return max(versions) if versions else -1

    # ----------------------------------------------------------------
    # Saving
    # ----------------------------------------------------------------

    def save_version(
        self,
        agent_name: str,
        business_config: BusinessAgentConfig,
        vapi_config: VapiAgentConfig,
        metadata: VersionMetadata,
    ) -> int:
        """Save a new version. Returns the version number."""
        version = metadata.version
        vdir = self._version_dir(agent_name, version)
        vdir.mkdir(parents=True, exist_ok=True)

        (vdir / "business_config.json").write_text(
            business_config.model_dump_json(indent=2)
        )
        (vdir / "vapi_config.json").write_text(
            vapi_config.model_dump_json(indent=2)
        )
        (vdir / "metadata.json").write_text(metadata.model_dump_json(indent=2))

        return version

    def save_baseline(
        self,
        agent_name: str,
        business_config: BusinessAgentConfig,
        vapi_config: VapiAgentConfig,
        eval_config: EvalConfig,
    ) -> None:
        """Save baseline (root-level) configs for an agent."""
        agent_dir = self._agent_dir(agent_name)
        agent_dir.mkdir(parents=True, exist_ok=True)

        (agent_dir / "business_config.json").write_text(
            business_config.model_dump_json(indent=2)
        )
        (agent_dir / "vapi_config.json").write_text(
            vapi_config.model_dump_json(indent=2)
        )
        (agent_dir / "eval_config.json").write_text(
            eval_config.model_dump_json(indent=2)
        )

    # ----------------------------------------------------------------
    # Merging configs for VAPI API
    # ----------------------------------------------------------------

    def merge_configs(
        self,
        business_config: BusinessAgentConfig,
        vapi_config: VapiAgentConfig,
    ) -> dict:
        """Merge business + VAPI configs into a VAPI Create Assistant payload.

        Maps our config schema to VAPI's expected API format.
        """
        # Build the model config
        model_config = {
            "provider": business_config.model_provider,
            "model": business_config.model_name,
            "temperature": business_config.temperature,
            "maxTokens": business_config.max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": business_config.system_prompt,
                }
            ],
        }

        # Build transcriber config
        transcriber_config = {
            "provider": vapi_config.transcriber.provider,
            "model": vapi_config.transcriber.model,
            "language": vapi_config.transcriber.language,
        }

        # Build voice config
        voice_config: dict = {
            "provider": vapi_config.voice.provider,
            "voiceId": vapi_config.voice.voice_id,
        }
        if vapi_config.voice.stability is not None:
            voice_config["stability"] = vapi_config.voice.stability
        if vapi_config.voice.similarity_boost is not None:
            voice_config["similarityBoost"] = vapi_config.voice.similarity_boost

        # Build analysis plan
        ap = vapi_config.analysis_plan
        analysis_plan = {
            "summaryPrompt": ap.summary_prompt,
            "structuredDataPrompt": ap.structured_data_prompt,
            "structuredDataSchema": ap.structured_data_schema,
            "successEvaluationPrompt": ap.success_evaluation_prompt,
            "successEvaluationRubric": ap.success_evaluation_rubric,
        }

        # Assemble full VAPI assistant payload
        payload = {
            "name": business_config.name,
            "firstMessage": business_config.first_message,
            "model": model_config,
            "transcriber": transcriber_config,
            "voice": voice_config,
            "analysisPlan": analysis_plan,
            "silenceTimeoutSeconds": vapi_config.silence_timeout_seconds,
            "maxDurationSeconds": vapi_config.max_duration_seconds,
            "recordingEnabled": True,
        }

        if vapi_config.background_sound:
            payload["backgroundSound"] = vapi_config.background_sound
        if vapi_config.hipaa_enabled:
            payload["hipaaEnabled"] = vapi_config.hipaa_enabled

        return payload

    # ----------------------------------------------------------------
    # Querying
    # ----------------------------------------------------------------

    def get_version_count(self, agent_name: str) -> int:
        """How many versions exist for an agent."""
        return self.get_latest_version(agent_name) + 1

    def get_version_history(self, agent_name: str) -> list[VersionMetadata]:
        """Get metadata for all versions, sorted by version number."""
        versions_dir = self._versions_dir(agent_name)
        if not versions_dir.exists():
            return []

        history = []
        for d in sorted(versions_dir.iterdir()):
            metadata_path = d / "metadata.json"
            if metadata_path.exists():
                meta = VersionMetadata.model_validate_json(metadata_path.read_text())
                history.append(meta)

        return sorted(history, key=lambda m: m.version)

    def list_agents(self) -> list[str]:
        """List all agent names in the config directory."""
        if not self.base_dir.exists():
            return []
        return [
            d.name
            for d in self.base_dir.iterdir()
            if d.is_dir() and (d / "business_config.json").exists()
        ]

    def agent_exists(self, agent_name: str) -> bool:
        """Check if an agent's config directory exists."""
        return (self._agent_dir(agent_name) / "business_config.json").exists()
