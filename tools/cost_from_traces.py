#!/usr/bin/env python3
"""Cost per task for the release runs, counting every model call in the traces.

Usage:
    python tools/cost_from_traces.py                 # table for all runs + summary
    python tools/cost_from_traces.py --calls         # also list each uncounted call
    python tools/cost_from_traces.py --json out.json # also write per-task numbers
    python tools/cost_from_traces.py --runs-dir some/other/dir

Standard library only. Reads release_runs/*.json and never writes to it.

What is in a run file
---------------------
Each release_runs/<task>.json holds two independent records of token usage:

1. state.usage: the saved usage record. Its request_ledger has one entry per
   model request (provider, model, uncached input, cache write, cache read,
   output and thinking tokens, estimated_cost_usd). state.usage.total_cost is
   the sum of those entries. This is the number RESULTS.md has summed so far.

2. state.history: the trace. Some entries (the agent's "thinking" and
   "assistant_response" blocks, and the reflector's "reflector_context"
   blocks) carry the token counts of the request that produced them, as
   usage_input_tokens (uncached + cache write + cache read),
   usage_cache_write_tokens, usage_cache_read_tokens, usage_output_tokens,
   usage_thinking_tokens and usage_output_includes_reasoning.

The two records do not cover the same set of calls. In most runs the usage
record has MORE requests than the trace has token counts, because many trace
turns were saved without a token count. In a few runs the opposite happens:
the usage record was restarted part-way through the run (for example on a
resume), so the trace shows earlier model calls, with token counts, that the
usage record never counted.

Method
------
For every run this script reports three numbers:

(a) usage record: state.usage.total_cost, as saved.

(b) uncounted calls: the cost of trace entries with a token count that cannot
    be found in the usage record. A trace entry is "found" when its token
    counts (input, cache write, cache read, output, thinking) are exactly
    equal to one request-ledger entry of the same provider, or to the sum of
    several consecutive ones (the solver adds follow-up requests of one turn
    onto the same trace entry). Both lists are in time order, so the search
    only moves forward. Ledger entries that no trace entry points to are
    fine: they are already inside (a). Trace entries that are not found are
    priced from their token counts.

(c) = (a) + (b).

Prices are the ones the solver itself uses (src/athanor/web_demo/app.py,
MODEL_PRICING_USD_PER_MTOK and the functions next to it), in USD per million
tokens:

    claude-opus-4-6          input 5.00, output 25.00,
                             cache write 1.25 x input, cache read 0.10 x input
    gemini-3.1-pro-preview   input 2.00, output 12.00 for requests with at
                             most 200,000 input tokens, otherwise 4.00 / 18.00

Thinking tokens are billed as output. For Claude the reported output count
already includes them (usage_output_includes_reasoning is true); for Gemini
they are reported separately and added. Re-pricing every request-ledger entry
with these rates reproduces its saved estimated_cost_usd, which the script
checks and reports.

Limits: the result is a lower bound
-----------------------------------
A model call can only be priced if the trace kept its token count. Trace
turns with no token count cannot be priced. Where such a turn sits in the
part of a run that the usage record did not cover, its cost is in neither (a)
nor (b). The script counts those turns per run (column "unpriced") so the
size of the gap is visible, but it adds nothing for them. The total is
therefore "at least" this much.

One way the matching could overcount: if a trace entry combined a counted
request with an uncounted one, it would not match and would be priced in
full. In the release runs this does not happen: in every affected run all
uncounted calls come before the first counted one, and matching without the
time-order rule gives the same result. --calls lists every uncounted call so
this can be checked by eye.

Rounding: totals are sums of unrounded per-task costs. The summary also
prints the sum of per-task costs rounded to cents, which differs by a few
cents.
"""

import argparse
import glob
import json
import os
import statistics
import sys

# USD per million tokens. Same values as src/athanor/web_demo/app.py.
ANTHROPIC_RATES = {
    "claude-opus-4": {"input": 5.00, "output": 25.00},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00},
    "claude-haiku": {"input": 0.80, "output": 4.00},
}
ANTHROPIC_CACHE_WRITE_MULTIPLIER = 1.25
ANTHROPIC_CACHE_READ_MULTIPLIER = 0.10
GEMINI_TIER_BREAKPOINT_TOKENS = 200_000
GEMINI_LOWER_TIER = {"input": 2.00, "output": 12.00}
GEMINI_UPPER_TIER = {"input": 4.00, "output": 18.00}

USAGE_KEYS = ("usage_input_tokens", "usage_output_tokens", "usage_thinking_tokens")


def _int(value):
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def provider_of(model):
    name = str(model or "").strip().lower()
    if name.startswith("claude-"):
        return "anthropic"
    if name.startswith("gemini-"):
        return "gemini"
    return ""


def price_request(model, uncached, cache_write, cache_read, output, thinking, output_includes_reasoning):
    """Cost in USD of one request, with the solver's own rates.

    Returns None for a model this script has no rates for.
    """
    name = str(model or "").strip().lower()
    generated = output if output_includes_reasoning else output + thinking
    if name.startswith("claude-"):
        rates = None
        for prefix, candidate in ANTHROPIC_RATES.items():
            if name.startswith(prefix):
                rates = candidate
        if rates is None:
            return None
        return (
            uncached * rates["input"]
            + cache_write * rates["input"] * ANTHROPIC_CACHE_WRITE_MULTIPLIER
            + cache_read * rates["input"] * ANTHROPIC_CACHE_READ_MULTIPLIER
            + generated * rates["output"]
        ) / 1_000_000.0
    if name.startswith("gemini-3.1-pro-preview") or name.startswith("gemini-3-pro-preview"):
        tier = GEMINI_LOWER_TIER if uncached <= GEMINI_TIER_BREAKPOINT_TOKENS else GEMINI_UPPER_TIER
        # The solver bills all Gemini prompt tokens at the input rate.
        return (uncached * tier["input"] + generated * tier["output"]) / 1_000_000.0
    return None


def ledger_calls(usage):
    """Requests the usage record counted, as comparable token tuples."""
    calls = []
    for entry in (usage or {}).get("request_ledger") or []:
        if not isinstance(entry, dict):
            continue
        uncached = _int(entry.get("input_tokens_uncached"))
        cache_write = _int(entry.get("cache_write_tokens"))
        cache_read = _int(entry.get("cache_read_tokens"))
        calls.append(
            {
                "provider": str(entry.get("provider") or provider_of(entry.get("model"))),
                "model": str(entry.get("model") or ""),
                "sig": (
                    uncached + cache_write + cache_read,
                    cache_write,
                    cache_read,
                    _int(entry.get("output_tokens")),
                    _int(entry.get("thinking_tokens")),
                ),
                "uncached": uncached,
                "includes_reasoning": bool(entry.get("output_includes_reasoning", False)),
                "saved_cost": float(entry.get("estimated_cost_usd", 0.0) or 0.0),
            }
        )
    return calls


def history_calls(history, config):
    """Trace entries that carry a token count, as comparable token tuples."""
    main_model = str((config or {}).get("model") or "claude-opus-4-6")
    reflector_model = str((config or {}).get("reflector_model") or "")
    calls = []
    for index, msg in enumerate(history or []):
        if not isinstance(msg, dict):
            continue
        billed_input = _int(msg.get("usage_input_tokens"))
        output = _int(msg.get("usage_output_tokens"))
        thinking = _int(msg.get("usage_thinking_tokens"))
        if billed_input <= 0 and output <= 0 and thinking <= 0:
            continue
        cache_write = _int(msg.get("usage_cache_write_tokens"))
        cache_read = _int(msg.get("usage_cache_read_tokens"))
        kind = str(msg.get("kind") or "")
        if kind == "reflector_context":
            model = str(msg.get("reflector_model") or reflector_model or main_model)
        else:
            model = main_model
        calls.append(
            {
                "index": index,
                "kind": kind,
                "provider": provider_of(model),
                "model": model,
                "sig": (billed_input, cache_write, cache_read, output, thinking),
                "uncached": max(0, billed_input - cache_write - cache_read),
                "includes_reasoning": bool(msg.get("usage_output_includes_reasoning", False)),
            }
        )
    return calls


def match_history_to_ledger(hist, ledger):
    """Mark each trace call as counted (found in the ledger) or not.

    Per provider, walk both lists forward. A trace call is counted when its
    token tuple equals one unused ledger entry at or after the current
    position, or the sum of several consecutive ones.
    """
    for call in hist:
        call["counted"] = False
    for provider in sorted({c["provider"] for c in hist}):
        entries = [e for e in ledger if e["provider"] == provider]
        pointer = 0
        for call in hist:
            if call["provider"] != provider:
                continue
            target = call["sig"]
            found_end = None
            for start in range(pointer, len(entries)):
                total = [0, 0, 0, 0, 0]
                for end in range(start, len(entries)):
                    sig = entries[end]["sig"]
                    for k in range(5):
                        total[k] += sig[k]
                    if tuple(total) == target:
                        found_end = end + 1
                        break
                    if total[0] > target[0] or total[3] > target[3]:
                        break
                if found_end is not None:
                    break
            if found_end is not None:
                call["counted"] = True
                pointer = found_end
    return hist


def count_unpriced_turns(history, hist):
    """Trace turns with no token count in the part the usage record missed.

    Only meaningful for runs that have uncounted calls. A turn starts at a
    "turn_divider" entry. Turns up to the last uncounted call that carry no
    token count are model calls that can be seen but not priced.
    """
    uncounted = [c["index"] for c in hist if not c["counted"]]
    if not uncounted:
        return 0
    last_uncounted = max(uncounted)
    with_usage = {c["index"] for c in hist}
    turns = 0
    unpriced = 0
    current_has_usage = True
    in_turn = False
    for index, msg in enumerate(history or []):
        if index > last_uncounted:
            break
        if isinstance(msg, dict) and msg.get("kind") == "turn_divider":
            if in_turn and not current_has_usage:
                unpriced += 1
            in_turn = True
            current_has_usage = False
            turns += 1
        elif index in with_usage:
            current_has_usage = True
    if in_turn and not current_has_usage:
        unpriced += 1
    return unpriced


def analyse_run(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    state = data.get("state", data)
    usage = state.get("usage") or {}
    config = state.get("config") or {}
    history = state.get("history") or []

    ledger = ledger_calls(usage)
    hist = match_history_to_ledger(history_calls(history, config), ledger)

    ledger_sum = sum(e["saved_cost"] for e in ledger)
    record_cost = float(usage.get("total_cost", ledger_sum) or 0.0)

    # Check that our rates reproduce the saved cost of every ledger entry.
    reprice_gap = 0.0
    for e in ledger:
        billed, cache_write, cache_read, output, thinking = e["sig"]
        cost = price_request(e["model"], e["uncached"], cache_write, cache_read, output, thinking, e["includes_reasoning"])
        reprice_gap += abs((cost if cost is not None else 0.0) - e["saved_cost"])

    uncounted = []
    unknown_model = 0
    for call in hist:
        if call["counted"]:
            continue
        billed, cache_write, cache_read, output, thinking = call["sig"]
        cost = price_request(
            call["model"], call["uncached"], cache_write, cache_read, output, thinking, call["includes_reasoning"]
        )
        if cost is None:
            unknown_model += 1
            cost = 0.0
        call["cost"] = cost
        uncounted.append(call)

    extra = sum(c["cost"] for c in uncounted)
    return {
        "task": os.path.splitext(os.path.basename(path))[0],
        "usage_record_cost": record_cost,
        "ledger_sum": ledger_sum,
        "ledger_requests": len(ledger),
        "trace_calls_with_tokens": len(hist),
        "uncounted_calls": len(uncounted),
        "uncounted_cost": extra,
        "cost_with_all_calls": record_cost + extra,
        "unpriced_turns": count_unpriced_turns(history, hist),
        "unknown_model_calls": unknown_model,
        "reprice_gap": reprice_gap,
        "uncounted_detail": uncounted,
    }


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Cost per task from release run traces.")
    parser.add_argument("--runs-dir", default=os.path.join(os.path.dirname(here), "release_runs"))
    parser.add_argument("--calls", action="store_true", help="list each uncounted call")
    parser.add_argument("--json", dest="json_out", default="", help="write per-task numbers to this file")
    args = parser.parse_args(argv)

    paths = sorted(glob.glob(os.path.join(args.runs_dir, "*.json")))
    if not paths:
        print("no run files found in %s" % args.runs_dir, file=sys.stderr)
        return 1
    rows = [analyse_run(p) for p in paths]

    print("Per task (USD). a = usage record, b = uncounted calls priced from the trace, c = a + b")
    print("%-10s %9s %9s %9s %7s %9s" % ("task", "a", "b", "c", "calls", "unpriced"))
    for r in rows:
        print(
            "%-10s %9.4f %9.4f %9.4f %7s %9s"
            % (
                r["task"],
                r["usage_record_cost"],
                r["uncounted_cost"],
                r["cost_with_all_calls"],
                r["uncounted_calls"] or "",
                r["unpriced_turns"] or "",
            )
        )

    affected = [r for r in rows if r["uncounted_calls"]]
    if args.calls:
        print()
        print("Uncounted calls (trace index, kind, model, input, cache write, cache read, output, thinking, USD)")
        for r in affected:
            for c in r["uncounted_detail"]:
                print("%-10s %5d %-18s %-24s %8d %8d %8d %7d %7d %8.4f" % ((r["task"], c["index"], c["kind"], c["model"]) + c["sig"] + (c["cost"],)))

    costs = [r["cost_with_all_calls"] for r in rows]
    record = [r["usage_record_cost"] for r in rows]
    total_a = sum(record)
    total_b = sum(r["uncounted_cost"] for r in rows)
    total_c = sum(costs)
    n = len(rows)

    print()
    print("Runs with calls in the trace that the usage record did not count: %d" % len(affected))
    print("%-10s %9s %9s %9s %7s %9s" % ("task", "a", "b", "c", "calls", "unpriced"))
    for r in sorted(affected, key=lambda x: x["cost_with_all_calls"]):
        print(
            "%-10s %9.2f %9.2f %9.2f %7d %9d"
            % (r["task"], r["usage_record_cost"], r["uncounted_cost"], r["cost_with_all_calls"], r["uncounted_calls"], r["unpriced_turns"])
        )

    print()
    print("SUMMARY (%d tasks)" % n)
    print("  (a) usage records              total $%.2f   mean $%.2f" % (total_a, total_a / n))
    print("  (b) uncounted calls            total $%.2f   (%d calls in %d runs)" % (total_b, sum(r["uncounted_calls"] for r in rows), len(affected)))
    print("  (c) all calls with a count     total $%.2f" % total_c)
    print(
        "  per-task costs rounded to cents first: (a) $%.2f, (b) $%.2f, (c) $%.2f"
        % (
            sum(round(x, 2) for x in record),
            sum(round(c, 2) - round(x, 2) for c, x in zip(costs, record)),
            sum(round(c, 2) for c in costs),
        )
    )
    print("  mean   $%.2f" % (total_c / n))
    print("  median $%.2f" % statistics.median(costs))
    print("  min    $%.2f" % min(costs))
    print("  max    $%.2f" % max(costs))
    print("  usage records alone: median $%.2f, min $%.2f, max $%.2f" % (statistics.median(record), min(record), max(record)))
    print(
        "  lower bound: %d trace turns in the uncounted part of those runs have no token count and are not priced"
        % sum(r["unpriced_turns"] for r in rows)
    )

    print()
    print("CHECKS")
    print("  ledger entries re-priced with this script's rates, total absolute difference: $%.6f" % sum(r["reprice_gap"] for r in rows))
    print("  usage total_cost minus sum of its ledger entries, total absolute difference: $%.6f" % sum(abs(r["usage_record_cost"] - r["ledger_sum"]) for r in rows))
    print("  uncounted calls with a model this script cannot price: %d" % sum(r["unknown_model_calls"] for r in rows))

    if args.json_out:
        slim = [{k: v for k, v in r.items() if k != "uncounted_detail"} for r in rows]
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(slim, handle, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
