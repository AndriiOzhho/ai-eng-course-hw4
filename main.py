"""An agent over the corpus of The Link (HW3): it decides when to search the documents, when to call tools and when
to answer.

    python main.py ask "your question"          # one question to the agent: the answer, the sources, the steps
    python main.py chat [--user anna]           # a conversation: /up, /down <what to fix>, /memory, /forget, /quit
    python main.py eval [--repeat 3]            # the task set (evals/tasks.json) with deterministic checks
    python main.py search "your question"       # the search of HW2 on its own (see the options with: search --help)

"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.dont_write_bytecode = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="one question to the agent")
    ask.add_argument("question")
    ask.add_argument("--user", default="researcher", help="id of the user: access rights, notes and memory")
    ask.add_argument("--show-trace", action="store_true", help="print every step: tool calls, statuses, tokens")
    answer = ask.add_mutually_exclusive_group()
    answer.add_argument("--yes", action="store_true", help="confirm a proposed action without asking (scripts)")
    answer.add_argument("--no", action="store_true", help="cancel a proposed action without asking")

    chat = commands.add_parser("chat", help="a conversation with the agent (memory between sessions)")
    chat.add_argument("--user", default="researcher", help="id of the user: access rights, notes and memory")
    chat.add_argument("--show-trace", action="store_true", help="print the tool calls of every answer")

    evaluate = commands.add_parser("eval", help="run the task set with deterministic checks")
    evaluate.add_argument("--repeat", type=int, default=1, help="runs of every task (the spread shows stability)")
    evaluate.add_argument("--only", help="comma-separated task ids")
    evaluate.add_argument("--lint", action="store_true", help="check the task file only (no model calls)")
    evaluate.add_argument("--tag", default="", help="a word added to the name of the result file")

    search = commands.add_parser("search", help="find the chunks for a question (the search of HW2)")
    search.add_argument("query")
    search.add_argument("--config", default="hybrid+rerank", choices=["vector", "bm25", "hybrid", "hybrid+rerank"])
    search.add_argument("--k", type=int, default=5, help="how many results")
    search.add_argument("--doc-type", choices=["law", "debate", "article", "book", "newspaper"])
    search.add_argument("--source", help="legislation, hansard, tna, parliament, wikipedia, gutenberg, trove")
    search.add_argument("--version", choices=["original", "enacted", "latest"], help="version of an Act")
    search.add_argument("--as-of", type=int, help="a year: Acts that came into force later are left out")
    search.add_argument("--group", action="append", default=["public"], help="access group (repeat for several)")

    args = parser.parse_args()
    if args.command == "ask":
        return ask_command(args)
    if args.command == "chat":
        return chat_command(args)
    if args.command == "eval":
        return eval_command(args)
    if args.command == "search":
        import search as S
        args.fixed = False          # HW3 uses only the structural chunks of HW2
        return S.run(args)
    return 1


def ask_command(args) -> int:
    from agent import Agent, Session, save_trace

    agent = Agent.from_config()
    prepare(agent)
    print(agent.info["endpoint"], "| prompts", agent.info["prompts"])
    session = Session()
    trace = agent.turn(args.user, args.question, session)
    path = save_trace(trace)
    if args.show_trace:
        for step in trace["steps"]:
            print(f"  step {step['n']} ({step['kind']}): {step['tokens_in']}+{step['tokens_out']} tokens, "
                  f"{step['seconds']} s, finish={step['finish']}")
            for call in step["tool_calls"]:
                print(f"    {call['name']}({call['arguments']}) -> {call['status']}, {len(call['sources'])} sources")
                if call["status"] != "ok":
                    print(f"      {call['result'][:160]}")
    print()
    print(trace["answer"])
    print(f"\nstop {trace['stop']}{' (partial)' if trace['partial'] else ''} | {len(trace['steps'])} model calls | "
          f"{trace['tokens_in'] + trace['tokens_out']} tokens | ${trace['usd']:.4f} | {trace['seconds']} s | trace -> "
          f"{path.relative_to(path.parents[2])}")
    ask_confirmation(agent, args.user, session, args.yes, args.no)
    return 0


def prepare(agent) -> None:
    """Set up the search before the first question (the first run downloads the models: a few minutes)."""
    print("Preparing the search (the very first run downloads the models, a few minutes)...", flush=True)
    seconds = agent.prepare()
    if seconds > 5:
        print(f"ready in {seconds:.0f} s")


def ask_confirmation(agent, user: str, session, yes: bool = False, no: bool = False) -> None:
    """The confirmation of a proposed action is asked here, in the interface, not inside the agent loop."""
    if not session.pending:
        return
    print(f"\nThe agent proposes to {session.pending['summary']}.")
    approve = yes or (not no and input("Confirm? [y/N] ").strip().lower() in ("y", "yes", "т", "так"))
    outcome = agent.confirm(user, session, approve)
    print(f"{outcome['message']} (status {outcome['status']}, attempts {outcome.get('attempts', 0)})")


def chat_command(args) -> int:
    from agent import Agent, Session, save_trace

    agent = Agent.from_config()
    prepare(agent)
    print(agent.info["endpoint"], "| prompts", agent.info["prompts"])
    print(f"user {args.user}, access {agent.groups_for(args.user)}. Commands: /up, /down <what to fix>, /memory, "
          "/forget [key | feedback | all], /quit")
    session = Session()
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question in ("/quit", "/exit"):
            return 0
        if question == "/memory":
            print("facts:", agent.memory.facts(args.user) or "none")
            print("feedback rules:", agent.memory.rules(args.user) or "none")
            print("ratings:", agent.memory.ratings(args.user))
            continue
        if question == "/up" or question.startswith("/down"):
            rating = "up" if question == "/up" else "down"
            comment = question[len("/down"):].strip() if rating == "down" else ""
            status = agent.memory.feedback(args.user, rating, comment)["status"]
            print({"counted": "thanks, noted",
                   "rule_saved": "noted: the next answers will follow this rule (see /memory)",
                   "already_known": "this rule is already kept",
                   "need_comment": "please say what was wrong: /down <what to fix>"}[status])
            continue
        if question.startswith("/forget"):
            key = question.split(maxsplit=1)[1] if " " in question else None
            removed = agent.memory.forget(args.user, None if key in (None, "all") else key)
            print(f"forgotten: {', '.join(removed) or 'nothing'}")
            continue
        trace = agent.turn(args.user, question, session)
        save_trace(trace)
        if args.show_trace:
            for step in trace["steps"]:
                for call in step["tool_calls"]:
                    print(f"  [{step['kind']}] {call['name']}({call['arguments']}) -> {call['status']}")
        print(f"\n{trace['answer']}")
        print(f"  ({trace['stop']}{', partial' if trace['partial'] else ''} | {len(trace['steps'])} model calls | "
              f"${trace['usd']:.4f}{' | earlier messages dropped: ' + str(trace['history_dropped']) if trace.get('history_dropped') else ''})")
        ask_confirmation(agent, args.user, session)


def eval_command(args) -> int:
    import evals

    tasks = evals.load_tasks()
    problems = evals.lint(tasks)
    for p in problems:
        print("LINT:", p)
    if args.lint or problems:
        print(f"{len(tasks)} tasks, {len(problems)} problems")
        return 1 if problems else 0
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]

    from agent import Agent

    agent = Agent.from_config()
    prepare(agent)
    print(agent.info["endpoint"], "| prompts", agent.info["prompts"], f"| {len(tasks)} tasks x {args.repeat}")
    result = evals.run(agent, tasks, args.repeat)
    path = evals.save(result, agent.info, args.tag)
    print("\n" + json.dumps(result["summary"], ensure_ascii=False))
    print("->", path.relative_to(path.parents[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
