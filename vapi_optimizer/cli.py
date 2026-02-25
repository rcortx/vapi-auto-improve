"""CLI entry point for the VAPI Voice Agent Optimizer.

Commands:
    optimize  — Run the full optimization loop
    evaluate  — Evaluate a specific agent version
    history   — Show optimization history for an agent
    init      — Initialize agent configs (already done for sdr_agent)
    list      — List all agents and their versions
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from dotenv import load_dotenv


def _setup_logging(verbose: bool = False, log_file: str | None = None) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, mode="w"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def _load_env() -> tuple[str, str]:
    """Load API keys from .env file.

    VAPI_API_KEY is required. ANTHROPIC_API_KEY is optional — when absent,
    the system runs entirely on VAPI Chat API (Claude Sonnet 4.5) as the LLM backend.
    """
    load_dotenv()
    vapi_key = os.getenv("VAPI_API_KEY", "")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")

    if not vapi_key:
        print("ERROR: VAPI_API_KEY not set. Add it to .env file.")
        sys.exit(1)
    if not anthropic_key:
        print(
            "WARNING: ANTHROPIC_API_KEY not set. Running in VAPI-only mode "
            "(using VAPI Chat API with Claude Sonnet 4.5 as the LLM backend)."
        )

    return vapi_key, anthropic_key


def _build_services(vapi_key: str, anthropic_key: str, eval_config_name: str = "eval_config.json"):
    """Construct all service objects.

    Sets up the LLM provider chain:
    - If ANTHROPIC_API_KEY is set: Anthropic (primary) -> VAPI Chat (fallback)
    - If ANTHROPIC_API_KEY is empty: VAPI Chat only
    """
    from vapi_optimizer.config_manager import ConfigManager
    from vapi_optimizer.conversation_runner import ConversationRunner
    from vapi_optimizer.evaluator import Evaluator
    from vapi_optimizer.llm_provider import LLMProvider
    from vapi_optimizer.optimizer import Optimizer
    from vapi_optimizer.transcript_store import TranscriptStore
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=vapi_key)

    # Build LLM provider chain
    vapi_chat = VapiChatBackend(vapi_client=vapi)
    primary = None
    if anthropic_key:
        from vapi_optimizer.anthropic_client import AnthropicClient

        primary = AnthropicClient(api_key=anthropic_key)

    llm = LLMProvider(primary=primary, fallback=vapi_chat)

    config_mgr = ConfigManager(eval_config_name=eval_config_name)
    transcript_store = TranscriptStore()
    runner = ConversationRunner(
        vapi_client=vapi,
        llm=llm,
        transcript_store=transcript_store,
    )
    evaluator = Evaluator(
        llm=llm,
        vapi_client=vapi,
        transcript_store=transcript_store,
    )
    optimizer = Optimizer(
        vapi_client=vapi,
        llm=llm,
        config_manager=config_mgr,
        evaluator=evaluator,
        conversation_runner=runner,
        transcript_store=transcript_store,
    )

    return {
        "vapi": vapi,
        "llm": llm,
        "config_mgr": config_mgr,
        "transcript_store": transcript_store,
        "runner": runner,
        "evaluator": evaluator,
        "optimizer": optimizer,
    }


def cmd_optimize(args: argparse.Namespace) -> None:
    """Run the full optimization loop."""
    vapi_key, anthropic_key = _load_env()
    eval_config_name = getattr(args, "eval_config", None) or "eval_config.json"
    services = _build_services(vapi_key, anthropic_key, eval_config_name=eval_config_name)

    config_mgr = services["config_mgr"]
    if not config_mgr.agent_exists(args.agent):
        print(f"ERROR: Agent '{args.agent}' not found in agents_config/")
        print(f"Available agents: {config_mgr.list_agents()}")
        sys.exit(1)

    optimizer = services["optimizer"]
    state = optimizer.optimize(
        agent_name=args.agent,
        max_iterations=args.max_iterations,
        num_candidates=args.candidates,
        test_mode=args.mode,
        manual_validation=args.manual,
    )

    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS")
    print("=" * 60)
    print(f"Agent: {args.agent}")
    print(f"Status: {state.status.value}")
    print(f"Version: v{state.starting_version} -> v{state.best_version}")
    print(f"Best Score: {state.best_score:.2f}/10")
    print(f"Iterations: {len(state.iteration_history)}")

    if state.iteration_history:
        print("\nIteration History:")
        for ir in state.iteration_history:
            marker = "+" if ir.accepted else "-"
            print(
                f"  [{marker}] Iter {ir.iteration}: "
                f"baseline={ir.baseline_score:.2f} -> "
                f"best_candidate={ir.best_candidate_score:.2f} "
                f"({'ACCEPTED' if ir.accepted else 'REJECTED'})"
            )
            if ir.changes_summary:
                print(f"       Changes: {ir.changes_summary}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate a specific agent version."""
    vapi_key, anthropic_key = _load_env()
    eval_config_name = getattr(args, "eval_config", None) or "eval_config.json"
    services = _build_services(vapi_key, anthropic_key, eval_config_name=eval_config_name)

    config_mgr = services["config_mgr"]
    if not config_mgr.agent_exists(args.agent):
        print(f"ERROR: Agent '{args.agent}' not found.")
        sys.exit(1)

    # Load configs
    if args.version is not None:
        business, vapi_cfg, meta = config_mgr.load_version(args.agent, args.version)
        _, _, eval_cfg = config_mgr.load_baseline(args.agent)
        version = args.version
    else:
        business, vapi_cfg, eval_cfg, version = config_mgr.load_latest(args.agent)

    print(f"Evaluating {args.agent} version {version}...")

    # Merge and create assistant
    merged = config_mgr.merge_configs(business, vapi_cfg)
    vapi = services["vapi"]
    assistant = vapi.create_assistant(merged)

    try:
        runner = services["runner"]
        scenario_results = runner.run_all_scenarios(
            assistant_id=assistant.id,
            scenarios=eval_cfg.test_scenarios,
            num_runs=eval_cfg.num_eval_runs_per_scenario,
            mode=args.mode,
        )

        evaluator = services["evaluator"]
        result = evaluator.evaluate(
            scenario_results=scenario_results,
            business_config=business,
            eval_config=eval_cfg,
            agent_name=args.agent,
            version=version,
            transcript_type=f"eval-v{version}",
        )

        print(f"\nOverall Score: {result.overall_score:.2f}/10")
        print(f"  VAPI Score: {result.vapi_score:.2f}/10")
        print(f"  Anthropic Score: {result.anthropic_score:.2f}/10")
        print("\nScenario Scores:")
        for name, score in sorted(result.scenario_scores.items()):
            print(f"  {name}: {score:.2f}")
        print("\nCriterion Scores:")
        for name, score in sorted(result.criterion_scores.items()):
            print(f"  {name}: {score:.2f}")
        print(f"\nTranscripts saved: {len(result.transcript_paths)} files")

    finally:
        vapi.delete_assistant(assistant.id)


def cmd_history(args: argparse.Namespace) -> None:
    """Show optimization history for an agent."""
    from vapi_optimizer.config_manager import ConfigManager

    config_mgr = ConfigManager()
    if not config_mgr.agent_exists(args.agent):
        print(f"ERROR: Agent '{args.agent}' not found.")
        sys.exit(1)

    history = config_mgr.get_version_history(args.agent)

    if not history:
        print(f"No versions found for {args.agent}.")
        print("Run 'optimize' to create the first version.")
        return

    print(f"\nVersion History for {args.agent}:")
    print("-" * 60)
    for meta in history:
        parent = f" (from v{meta.parent_version})" if meta.parent_version is not None else ""
        print(f"  v{meta.version}{parent}")
        print(f"    Score: {meta.overall_score:.2f}/10")
        print(f"    Date: {meta.timestamp}")
        print(f"    Summary: {meta.improvement_summary}")
        if meta.changes_made:
            print(f"    Changes: {', '.join(meta.changes_made)}")
        print()

    latest = history[-1]
    print(f"Latest: v{latest.version} (score: {latest.overall_score:.2f})")


def cmd_list(args: argparse.Namespace) -> None:
    """List all agents and their versions."""
    from vapi_optimizer.config_manager import ConfigManager

    config_mgr = ConfigManager()
    agents = config_mgr.list_agents()

    if not agents:
        print("No agents found in agents_config/")
        return

    print("\nAvailable Agents:")
    print("-" * 40)
    for agent in agents:
        latest = config_mgr.get_latest_version(agent)
        count = config_mgr.get_version_count(agent)
        version_str = f"v{latest}" if latest >= 0 else "no versions"
        print(f"  {agent}: {count} versions (latest: {version_str})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VAPI Voice Agent Optimizer — Automatically improve voice agents "
        "through iterative evaluation and optimization.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    parser.add_argument("--log-file", help="Write all log output to this file (in addition to console)")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # optimize
    opt_p = subparsers.add_parser(
        "optimize", help="Run the full optimization loop"
    )
    opt_p.add_argument(
        "--agent", required=True, help="Agent name (e.g., sdr_agent)"
    )
    opt_p.add_argument(
        "--max-iterations", type=int, default=None, help="Max iterations (default: from eval_config)"
    )
    opt_p.add_argument(
        "--candidates", type=int, default=None, help="K candidates per iteration (default: from eval_config)"
    )
    opt_p.add_argument(
        "--mode",
        choices=["eval", "chat"],
        default="chat",
        help="Testing mode: 'chat' (default, LLM-simulated caller) or 'eval' (VAPI Evals API)",
    )
    opt_p.add_argument(
        "--manual",
        action="store_true",
        help="Enable manual voice validation of candidates",
    )
    opt_p.add_argument(
        "--eval-config",
        default=None,
        help="Eval config filename (default: eval_config.json). Use 'basic_eval_config.json' for a quick smoke test with 1 scenario and 1 run.",
    )

    # evaluate
    eval_p = subparsers.add_parser(
        "evaluate", help="Evaluate a specific agent version"
    )
    eval_p.add_argument("--agent", required=True, help="Agent name")
    eval_p.add_argument(
        "--version", type=int, default=None, help="Version to evaluate (default: latest)"
    )
    eval_p.add_argument(
        "--mode", choices=["eval", "chat"], default="chat", help="Testing mode: 'chat' (default) or 'eval' (VAPI Evals API)"
    )
    eval_p.add_argument(
        "--eval-config",
        default=None,
        help="Eval config filename (default: eval_config.json). Use 'basic_eval_config.json' for a quick smoke test.",
    )

    # history
    hist_p = subparsers.add_parser(
        "history", help="Show optimization history"
    )
    hist_p.add_argument("--agent", required=True, help="Agent name")

    # list
    subparsers.add_parser("list", help="List all agents and versions")

    args = parser.parse_args()
    _setup_logging(args.verbose, getattr(args, "log_file", None))

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "optimize": cmd_optimize,
        "evaluate": cmd_evaluate,
        "history": cmd_history,
        "list": cmd_list,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
