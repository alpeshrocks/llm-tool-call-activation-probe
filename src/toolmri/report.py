"""Rebuild `results/RESULTS.md` and the tables in the README from the stored result files."""

import json
from pathlib import Path
from typing import Any

from toolmri.freeze import RESULTS, ROOT
from toolmri.steering import spread_layers

RUNS = (
    ("gpt-full", "home12", "Scratch GPT, 3.4M"),
    ("gpt-full", "support12", "Scratch GPT, tools it never saw"),
    ("qwen2.5-0.5b", "support12", "Qwen2.5 0.5B, 4-bit"),
    ("qwen2.5-0.5b", "home12", "Qwen2.5 0.5B, 4-bit"),
    ("qwen2.5-1.5b", "support12", "Qwen2.5 1.5B, 4-bit"),
    ("qwen2.5-1.5b", "home12", "Qwen2.5 1.5B, 4-bit"),
)
TWINS = ("gpt-lora", "gpt-pretrained", "gpt-random-0", "gpt-random-1", "gpt-random-2")
SIGNALS = (
    "hidden state margin",
    "hidden state gap (paper)",
    "words of the request",
    "words, same reader",
    "own probability of the name",
    "own margin, whole names",
    "own margin, first token",
    "words + own probability",
    "words + own probability + hidden state",
    "same model, request only",
    "words + own probability + request only",
    "words + own probability + request only + hidden state",
)
MISSING = "not yet run"
NOT_RUN = "not run"  # not planned: that model never names an offered tool there
BEGIN, END = "<!-- tables: made by `toolmri report` -->", "<!-- end of tables -->"

Result = dict[str, Any]


def load_result(model: str, catalog: str, prefix: str = "") -> Result | None:
    path = RESULTS / f"{prefix}{model}-{catalog}.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def pct(value: float | None) -> str:
    return "n/a" if value is None or value != value else f"{100 * value:.1f}%"


def span(low: float, high: float) -> str:
    return f"[{100 * low:.1f}, {100 * high:.1f}]"


def signed_span(low: float, high: float) -> str:
    return f"[{100 * low:+.1f}, {100 * high:+.1f}]"


def num(value: float) -> str:
    return "n/a" if value != value else f"{value:.2f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def reading_table() -> str:
    rows = []
    for model, catalog, title in RUNS:
        r = load_result(model, catalog)
        if r is None:
            rows.append([title, catalog, *[MISSING] * 6])
            continue
        words, alone = r["reading_against_words"], r.get("reading_against_request_only")
        rows.append(
            [
                title,
                catalog,
                pct(r["model"]["right_tool"]["share"]),
                f"{pct(words['hidden_state'])} (layer {words['layer']} of {r['run']['blocks']})",
                pct(words["rival"]),
                pct(alone["rival"]) if alone else NOT_RUN,
                _difference(words),
                _difference(alone) if alone else NOT_RUN,
            ]
        )
    head = [
        "Model",
        "Tools",
        "Model writes the right tool",
        "Hidden state points to it",
        "Words alone",
        "Same model, request only",
        "Hidden state minus words",
        "Hidden state minus request only",
    ]
    return table(head, rows)


def _difference(pair: Result) -> str:
    return f"{100 * pair['difference']:+.1f} {signed_span(*pair['interval'])}"


def _gain(gain: Result | None) -> str:
    if gain is None:
        return "n/a"
    low, high = gain["interval"]
    return f"{gain['auroc_gain']:+.3f} [{low:+.3f}, {high:+.3f}]"


def gate_table() -> str:
    rows = []
    for model, catalog, title in RUNS:
        r = load_result(model, catalog)
        if r is None:
            rows.append([title, catalog, *[MISSING] * 7])
            continue
        gate = r["gate"]
        counts = f"{gate['test_wrong']} of {gate['test_calls']}"
        if not gate["enough_errors"]:
            rows.append([title, catalog, counts, *["too few wrong calls"] * 6])
            continue
        signals = gate["signals"]
        rule = signals["hidden state margin"]["at_dev_threshold"]
        alone = signals.get("same model, request only")
        gain = gate.get("adding_it_to_the_request_only_reading")
        rows.append(
            [
                title,
                catalog,
                counts,
                num(signals["hidden state margin"]["auroc"]),
                num(signals["words of the request"]["auroc"]),
                num(alone["auroc"]) if alone else NOT_RUN,
                num(signals["own margin, whole names"]["auroc"]),
                _gain(gain),
                f"{pct(rule['caught_share'])} / {pct(rule['blocked_share'])}",
            ]
        )
    head = [
        "Model",
        "Tools",
        "Wrong calls",
        "Hidden state",
        "Words alone",
        "Same model, request only",
        "Model's own probability",
        "Gain from adding the hidden state to the other three",
        "Wrong caught / right blocked",
    ]
    return table(head, rows)


def steering_table() -> str:
    rows = []
    for model, catalog, title in RUNS:
        if (model, catalog) in (("gpt-full", "support12"),) or (
            model.startswith("qwen") and catalog == "home12"
        ):
            continue
        s, r = load_result(model, catalog, "steer-"), load_result(model, catalog)
        if s is None or r is None:
            rows.append([title, catalog, *[MISSING] * 6])
            continue
        c, layers = s["conditions"], spread_layers(r["run"]["blocks"])
        middle, last = layers[len(layers) // 2 - 1], layers[-1]
        for where, layer in (("middle", middle), ("last", last)):
            tool = c[f"tool@{layer}x1"]
            rows.append(
                [
                    title,
                    catalog,
                    f"{where} ({layer})",
                    pct(c["none@1x0"]["target"]),
                    f"{pct(tool['target'])} {span(tool['low'], tool['high'])}",
                    pct(c[f"output@{layer}x1"]["target"]),
                    pct(c[f"random@{layer}x1"]["target"]),
                    f"{pct(tool['not_offered'])} (was {pct(c['none@1x0']['not_offered'])})",
                ]
            )
    head = [
        "Model",
        "Tools",
        "Layer",
        "No push",
        "Tool difference",
        "Output direction",
        "Random direction",
        "Name not on offer after the push",
    ]
    return table(head, rows)


def control_table() -> str:
    rows = []
    for model in ("gpt-full", *TWINS):
        r = load_result(model, "home12")
        if r is None:
            rows.append([model, *[MISSING] * 4])
            continue
        layers = r["reading"]["name"]
        last = layers[-1]
        rows.append(
            [
                model,
                pct(r["model"]["right_tool"]["share"]),
                pct(r["model"]["right_when_forced_to_choose"]),
                pct(last["matches_request"]["share"]),
                pct(r["words"]["words"]["share"]),
            ]
        )
    head = [
        "Scratch GPT variant",
        "Writes the right tool",
        "Right when made to choose",
        "Last layer points to it",
        "Words alone",
    ]
    return table(head, rows)


def _layers(r: Result, position: str) -> str:
    rows = []
    for layer in r["reading"][position]:
        wrong = layer["on_wrong_calls"]
        share = layer["matches_request"]
        rows.append(
            [
                str(layer["layer"]),
                f"{pct(share['share'])} {span(share['low'], share['high'])}",
                pct(layer["matches_written"]),
                pct(layer["linear_matches_request"]),
                pct(layer["centred_matches_request"]),
                f"{pct(layer['shuffled_mean'])} (max {pct(layer['shuffled_max'])})",
                f"{wrong['right_tool']} / {wrong['written_tool']} / {wrong['another_tool']}",
            ]
        )
    head = [
        "Layer",
        "Points to the right tool",
        "Points to the written tool",
        "Trained linear reader",
        "Centred cosine",
        "Shuffled labels",
        "On wrong calls: right / written / other",
    ]
    return table(head, rows)


def _signal_rows(r: Result) -> str:
    rows = []
    for name in SIGNALS:
        s = r["gate"]["signals"].get(name)
        if s is None:
            continue
        rule = s["at_dev_threshold"]
        low, high = s["auroc_interval"]
        difference = (
            ""
            if "difference_interval" not in s
            else (
                f"{s['hidden_state_minus_this']:+.2f} "
                f"[{s['difference_interval'][0]:+.2f}, {s['difference_interval'][1]:+.2f}]"
            )
        )
        rows.append(
            [
                name,
                f"{num(s['auroc'])} [{num(low)}, {num(high)}]",
                difference,
                f"{rule['wrong_caught']} of {rule['wrong_calls']} ({pct(rule['caught_share'])})",
                f"{rule['right_blocked']} of {rule['right_calls']} ({pct(rule['blocked_share'])})",
            ]
        )
    head = [
        "Signal",
        "AUROC",
        "Hidden state margin minus this",
        "Wrong calls caught",
        "Right calls blocked",
    ]
    return table(head, rows)


def _run_section(model: str, catalog: str, title: str) -> str:
    r = load_result(model, catalog)
    if r is None:
        return f"## {title}, {catalog}\n\nNot yet run."
    run, m, gate = r["run"], r["model"], r["gate"]
    right = m["right_tool"]
    parts = [
        f"## {title}, {catalog}",
        f"Weights: `{run['revision']}`. {run['cases']} requests, {run['rows_per_wording']} per "
        f"wording, {run['prompt_tokens']} prompt tokens. Load average during the run "
        f"{run['load_average_range'][0]} to {run['load_average_range'][1]} on a shared machine.",
        f"On {right['n']} test requests from {m['wordings']} wordings the model wrote the right "
        f"tool {pct(right['share'])} {span(right['low'], right['high'])} of the time. "
        f"{m['wrong_but_offered']} calls were wrong but on offer; {m['not_offered']} named a tool "
        f"that was not on offer. The words of the request alone pick the right tool "
        f"{pct(r['words']['words']['share'])} of the time.",
        "### Reading, layer by layer, just before the name",
        _layers(r, "name"),
        "### Reading, layer by layer, at the end of the prompt",
        _layers(r, "call"),
        "### Gate",
        f"Layer {gate['layer']} (rule: {gate['layer_rule']}, {gate['dev_wrong']} wrong of "
        f"{gate['dev_calls']} dev calls). {gate['test_wrong']} of {gate['test_calls']} test calls "
        f"were wrong, across {gate['test_wordings_with_a_wrong_call']} wordings.",
    ]
    if gate["signals"]:
        if not gate["enough_errors"]:
            parts.append("Fewer than 10 wrong calls: read this table as counts, not as a ranking.")
        parts.append(_signal_rows(r))
        parts.append(
            "Thresholds were set on dev wordings to block at most 10% of right calls there."
        )
        rule = gate["disagreement_rule"]
        parts.append(
            table(
                ["Stop when this disagrees with the call", "Wrong caught", "Right blocked"],
                [
                    [
                        name,
                        f"{v['wrong_caught']} of {v['wrong_calls']} ({pct(v['caught_share'])})",
                        f"{v['right_blocked']} of {v['right_calls']} ({pct(v['blocked_share'])})",
                    ]
                    for name, v in rule.items()
                ],
            )
        )
        swap = gate["replacing_instead_of_stopping"]
        parts.append(
            f"Replacing the call with the tool the hidden state points to would fix "
            f"{swap['fixed']} calls and break {swap['broken']}."
        )
    parts += _checks(r)
    steer = load_result(model, catalog, "steer-")
    if steer is not None:
        parts += ["### Steering", _steer_rows(steer)]
    return "\n\n".join(parts)


def _never_trained(rows: list[Result]) -> str:
    body = [
        [
            row["network"],
            str(row["layer"]),
            pct(row["reading"]["rival"]),
            _difference(row["reading"]),
            num(row["auroc"]),
            f"{row['hidden_state_minus_this']:+.2f} [{row['difference_interval'][0]:+.2f}, "
            f"{row['difference_interval'][1]:+.2f}]",
        ]
        for row in rows
    ]
    head = [
        "Random-weight network",
        "Layer chosen on dev",
        "Points to the right tool",
        "Trained minus this",
        "AUROC on the trained model's calls",
        "Trained minus this",
    ]
    return table(head, body)


def _checks(r: Result) -> list[str]:
    parts = []
    if "never_trained" in r:
        parts.append(_never_trained(r["never_trained"]))
    alone, free = r.get("reading_against_request_only"), r.get("free_writing_check")
    if alone:
        parts.append(
            f"Same model, request only: read at layer {alone['layer']}, {alone['pooling']}. It "
            f"points to the right tool {pct(alone['rival'])} of the time, against "
            f"{pct(alone['hidden_state'])} with the tools in the prompt."
        )
    for key, others in (
        ("adding_the_hidden_state", "words and own probability"),
        ("adding_it_to_the_request_only_reading", "words, own probability and request only"),
    ):
        if key in r["gate"]:
            gain = _gain(r["gate"][key])
            parts.append(f"AUROC gain from adding the hidden state to {others}: {gain}.")
    if free:
        parts.append(
            f"Forced opening against free writing: in {free['requests']} test requests the model "
            f"wrote a call by itself {free['wrote_a_call']} times, and "
            f"{free['same_name_as_forced']} of those named the same tool. Right tool: "
            f"{free['right_tool_free']} free, {free['right_tool_forced']} forced."
        )
    return parts


def _steer_rows(s: Result) -> str:
    rows = [
        [
            label,
            f"{pct(c['target'])} {span(c['low'], c['high'])}",
            pct(c["target_when_names_start_differently"]),
            pct(c["target_when_names_start_alike"]),
            pct(c["kept_source"]),
            pct(c["other_offered"]),
            pct(c["not_offered"]),
        ]
        for label, c in s["conditions"].items()
    ]
    head = [
        "Push (kind @ layer x strength)",
        "Wrote the target",
        "Names start differently",
        "Names start alike",
        "Kept the source",
        "Other offered tool",
        "Not offered",
    ]
    note = (
        f"{s['requests']} requests over all 132 ordered pairs; "
        f"{s['requests_whose_names_start_alike']} have names that share a first token. "
        "Intervals resample target tools."
    )
    return f"{note}\n\n{table(head, rows)}"


def summary_tables() -> str:
    return "\n\n".join(
        [
            "**Reading.** Test wordings only, state taken just before the tool name.",
            reading_table(),
            "**Gate.** How well each signal ranks wrong calls above right ones (AUROC; 0.5 is a "
            "coin flip). The last column is the hidden state at a threshold set on dev wordings.",
            gate_table(),
            "**Steering.** Share of requests where the model wrote the tool it was pushed towards. "
            "Every push has the same length.",
            steering_table(),
            "**What training adds.** The same reading with other weights, home12 test wordings.",
            control_table(),
        ]
    )


def readme_with_tables(text: str) -> str:
    before, rest = text.split(BEGIN, 1)
    after = rest.split(END, 1)[1]
    return f"{before}{BEGIN}\n\n{summary_tables()}\n\n{END}{after}"


def write_report(readme: Path = ROOT / "README.md") -> Path:
    body = "\n\n".join(
        [
            "# Results",
            "Made by `toolmri report` from the JSON files in this folder. Intervals are 95% and "
            "resample whole wordings, because rows from one wording are not independent.",
            "**What was chosen where.** Tool vectors and the word reader are fitted on `seen` and "
            "`fit` wordings. The gate layer, the request-only setting, the thresholds and the "
            "combined signals are chosen or trained on `dev` wordings. Every number below is "
            "from `test` wordings, which were used for no choice. The layer-by-layer tables show "
            "test results for all layers for information; no layer was picked from them. Steering "
            "has no tuned setting.",
            "Layer 0 is the token embedding. The token read is the same in every prompt, so layer "
            "0 cannot tell requests apart and always names the first tool in a fixed order.",
            summary_tables(),
            *[_run_section(*run) for run in RUNS],
        ]
    )
    path = RESULTS / "RESULTS.md"
    path.write_text(body + "\n", "utf-8")
    text = readme.read_text("utf-8")
    if BEGIN in text:
        readme.write_text(readme_with_tables(text), "utf-8")
    return path
