"""Unified FinOps CLI; external calls and mutations require explicit opt-in."""
import argparse
import asyncio
import json
from pathlib import Path
from .powerbi import PowerBIConfig, PowerBIConnector, PowerBIError
from .application import FinOpsApplication, live_operator
from .selection import (
    SelectionError,
    add_selection_arguments,
    selection_from_namespace,
)

ROOT = Path(__file__).resolve().parents[1]


def _print_json(value):
    print(json.dumps(value, ensure_ascii=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    # Existing FinOps facade commands are preserved unchanged.
    sub.add_parser("check")
    sub.add_parser("report")
    h = sub.add_parser("history")
    h.add_argument("--live", action="store_true", required=True)
    a = sub.add_parser("ask")
    a.add_argument("--live", action="store_true", required=True)
    a.add_argument("--question", required=True)
    a.add_argument("--selection-json", required=True)
    a.add_argument("--include-report", action="store_true")

    # Unified application commands.
    for name in ("preview", "narration"):
        command = sub.add_parser(name)
        add_selection_arguments(command)

    chat = sub.add_parser("chat", help="Unified interactive shell or one-shot ask")
    chat.add_argument("--live", action="store_true",
                      help="Explicitly allow local model calls / external operations")
    chat.add_argument("--question", help="One-shot question; omit for interactive shell")
    chat.add_argument("--include-report", action="store_true")
    chat.add_argument("--narration", action="store_true",
                      help="Attach local dashboard narration to a released answer")
    chat.add_argument("--preview", action="store_true",
                      help="Attach local period preview totals")
    chat.add_argument("--report-file", help="Write a markdown report for a one-shot answer")
    add_selection_arguments(chat)

    voice = sub.add_parser("voice", help="Voice Agent V2 local microphone/speakers client")
    voice.add_argument("--live", action="store_true",
                       help="Start the live Windows voice client (local mic/speakers)")
    voice.add_argument("--language", choices=("en", "fr"), default="en")
    voice.add_argument("--model-path")
    voice.add_argument("--headphones", action="store_true")
    voice.add_argument("--auto-confirm", action="store_true")
    voice.add_argument("--max-turns", type=int, default=3)
    voice.add_argument("--threshold", type=int, default=350)
    voice.add_argument("--input-device", type=int)
    voice.add_argument("--output-device", type=int)
    voice.add_argument("--include-report", action="store_true")
    add_selection_arguments(voice)

    ops = sub.add_parser("ops", help="Read-only and explicitly confirmed operations")
    ops.add_argument("operation", choices=(
        "list", "powerbi-check", "powerbi-history", "refresh", "update-views"))
    ops.add_argument("--live", action="store_true")
    ops.add_argument("--confirm", help="Exact confirmation token for mutative operations")
    add_selection_arguments(ops)

    args = p.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass

    if args.action in ("preview", "narration"):
        from . import reporting
        try:
            selection = selection_from_namespace(args)
            if args.action == "preview":
                out = {"selection": selection,
                       "preview": reporting.preview_summary(selection, ROOT)}
            else:
                out = {"selection": selection,
                       "narration": reporting.generate_narration(selection, ROOT)}
        except SelectionError as exc:
            _print_json({"status": "error", "reason": str(exc)})
            return 2
        except Exception as exc:
            _print_json({"status": "error", "error_type": type(exc).__name__})
            return 1
        _print_json(out)
        return 0

    if args.action == "chat":
        from .operations import FinOpsOperations
        from .unified import UnifiedFinOpsApp
        try:
            selection = (selection_from_namespace(args)
                         if (args.selection_json or args.mode) else None)
        except SelectionError as exc:
            _print_json({"status": "error", "reason": str(exc)})
            return 2
        if args.question and selection is None:
            _print_json({"status": "error", "reason": "Provide a period selection"})
            return 2
        connector = PowerBIConnector(PowerBIConfig.from_env())
        harness = None
        if args.live:
            try:
                from .harness import build_live_harness
                harness = build_live_harness(ROOT)
            except Exception as exc:
                _print_json({"status": "error", "reason": "live harness initialization failed",
                             "error_type": type(exc).__name__})
                return 1
        app = UnifiedFinOpsApp(
            ROOT, harness=harness, connector=connector,
            operations=FinOpsOperations(connector), allow_live=bool(args.live))
        if args.question:
            out = asyncio.run(app.ask(
                args.question, selection, include_report=args.include_report,
                include_narration=args.narration, include_preview=args.preview,
                report_path=args.report_file))
            _print_json(out)
            return 0 if out.get("status") == "released" else 3
        try:
            asyncio.run(app.run_interactive(
                selection=selection, include_report=args.include_report))
        except (EOFError, KeyboardInterrupt):
            _print_json({"status": "cancelled"})
            return 130
        return 0

    if args.action == "voice":
        from .unified import launch_voice
        try:
            if args.live:
                selection = selection_from_namespace(args)
                out = launch_voice(
                    selection, live=True, language=args.language,
                    model_path=args.model_path, headphones=args.headphones,
                    auto_confirm=args.auto_confirm, max_turns=args.max_turns,
                    threshold=args.threshold, input_device=args.input_device,
                    output_device=args.output_device,
                    include_report=args.include_report, root=ROOT)
            else:
                out = launch_voice(
                    None, live=False, language=args.language,
                    model_path=args.model_path, root=ROOT)
        except SelectionError as exc:
            _print_json({"status": "error", "reason": str(exc)})
            return 2
        except Exception as exc:
            _print_json({"status": "error", "error_type": type(exc).__name__})
            return 1
        _print_json(out)
        return 0

    if args.action == "ops":
        from .operations import (
            ConfirmationRequired,
            FinOpsOperations,
            OPERATION_TOKENS,
        )
        connector = PowerBIConnector(PowerBIConfig.from_env())
        operations = FinOpsOperations(connector)
        if args.operation == "list":
            _print_json({"operations": operations.catalog(),
                         "tokens": OPERATION_TOKENS})
            return 0
        if args.operation == "powerbi-check":
            _print_json(operations.powerbi_check())
            return 0
        if args.operation in ("powerbi-history", "refresh", "update-views"):
            if not args.live:
                _print_json({"status": "live_required", "operation": args.operation})
                return 3
        try:
            if args.operation == "powerbi-history":
                out = operations.powerbi_history()
            elif args.operation == "refresh":
                out = operations.refresh_powerbi(confirmation=args.confirm)
            else:
                try:
                    selection = selection_from_namespace(args)
                except SelectionError as exc:
                    _print_json({"status": "error", "reason": str(exc)})
                    return 2
                out = operations.update_powerbi_views(
                    selection, confirmation=args.confirm)
        except ConfirmationRequired as exc:
            _print_json({"status": "confirmation_required",
                         "operation": exc.operation,
                         "expected_token": exc.expected_token})
            return 2
        except PowerBIError as exc:
            _print_json({"status": "error", "reason": str(exc)})
            return 1
        except Exception as exc:
            _print_json({"status": "error", "error_type": type(exc).__name__})
            return 1
        _print_json(out)
        return 0

    connector = PowerBIConnector(PowerBIConfig.from_env())
    try:
        if args.action == "check":
            out = connector.check()
        elif args.action == "report":
            out = connector.report()
        elif args.action == "history":
            out = connector.latest_refresh()
        else:
            selection = json.loads(args.selection_json)
            if not isinstance(selection, dict):
                p.error("selection must be a JSON object")
            app = FinOpsApplication(live_operator(ROOT), connector)
            # Only expose released user-facing answer and optional link, not traces/prompts.
            out = app.ask(args.question, selection, include_report=args.include_report)
            out.pop("trace")
        print(json.dumps(out, ensure_ascii=False))
        return 0
    except PowerBIError as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
