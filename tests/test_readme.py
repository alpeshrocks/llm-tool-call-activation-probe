"""The README may only say what the result files say."""

import json

from toolmri import report
from toolmri.freeze import RESULTS, ROOT


def test_readme_tables_match_the_stored_results() -> None:
    text = (ROOT / "README.md").read_text("utf-8")
    assert report.BEGIN in text
    assert report.readme_with_tables(text) == text
    assert (RESULTS / "RESULTS.md").read_text("utf-8").count("## ") > 0


def test_hand_written_readme_numbers_come_from_the_result_files() -> None:
    def load(name: str) -> dict:  # type: ignore[type-arg]
        return json.loads((RESULTS / f"{name}.json").read_text("utf-8"))

    gpt, small, large = (
        load(n) for n in ("gpt-full-home12", "qwen2.5-0.5b-support12", "qwen2.5-1.5b-support12")
    )
    push = {n: load(f"steer-{n}")["conditions"] for n in ("gpt-full-home12",)}
    push["small"] = load("steer-qwen2.5-0.5b-support12")["conditions"]
    push["large"] = load("steer-qwen2.5-1.5b-support12")["conditions"]

    def score(result: dict, name: str) -> str:  # type: ignore[type-arg]
        return f"{result['gate']['signals'][name]['auroc']:.2f}"

    def caught(result: dict) -> tuple[int, int, int, int]:  # type: ignore[type-arg]
        rule = result["gate"]["signals"]["hidden state margin"]["at_dev_threshold"]
        return tuple(  # type: ignore[return-value]
            rule[k] for k in ("wrong_caught", "wrong_calls", "right_blocked", "right_calls")
        )

    def gain(result: dict) -> str:  # type: ignore[type-arg]
        found = result["gate"]["adding_it_to_the_request_only_reading"]
        low, high = found["interval"]
        return f"{found['auroc_gain']:.3f}", f"from {low:+.3f} to {high:+.3f}"  # type: ignore[return-value]

    def whole(model: str, label: str, key: str = "target") -> str:
        return f"{100 * push[model][label][key]:.0f}%"

    twins = [f"{row['auroc']:.2f}" for row in gpt["never_trained"]]
    a, b = caught(small), caught(large)
    wrong = {
        n: r["reading"]["name"][r["gate"]["layer"]]["on_wrong_calls"]
        for n, r in (("gpt", gpt), ("small", small))
    }
    swap = [r["gate"]["replacing_instead_of_stopping"] for r in (small, large)]
    free = [r["free_writing_check"] for r in (small, large)]
    home = "gpt-full-home12"
    expected = [
        f"wrong calls at {score(gpt, 'hidden state margin')} AUROC",
        f"words of the request alone reach {score(gpt, 'words of the request')}",
        f"random weights reach {twins[0]}, {twins[1]} and {twins[2]}",
        f"it scores {score(small, 'hidden state margin')}, against "
        f"{score(small, 'words of the request')} for the words and "
        f"{score(small, 'own margin, whole names')} for the model's own probability",
        f"already scores {score(small, 'same model, request only')}",
        f"gains {gain(small)[0]}",
        gain(small)[1],
        f"gain is {gain(large)[0]}, {gain(large)[1]}",
        f"caught {a[0]} of Qwen 0.5B's {a[1]} wrong calls and blocked {a[2]} of {a[3]} right",
        f"caught {b[0]} of {b[1]} and blocked {b[2]} of {b[3]}",
        f"layer {small['gate']['layer']} pointed to the right one in "
        f"{wrong['small']['right_tool']} of {wrong['small']['n']} cases",
        f"{wrong['gpt']['written_tool']} of {wrong['gpt']['n']}, against "
        f"{wrong['gpt']['right_tool']} for the right tool",
        f"fix {swap[0]['fixed']} and break {swap[0]['broken']} for Qwen 0.5B",
        f"fix {swap[1]['fixed']} and break {swap[1]['broken']}",
        f"switched {whole(home, 'tool@6x1')} of requests in the 3.4M GPT, "
        f"{whole('small', 'tool@24x1')} in Qwen 0.5B and {whole('large', 'tool@28x1')} in",
        f"({whole('small', 'output@24x1')} and {whole('large', 'output@28x1')})",
        f"did worse ({whole(home, 'output@6x1')})",
        f"{100 * push['small']['tool@12x1']['target']:.1f}% and "
        f"{100 * push['large']['tool@14x1']['target']:.1f}%, against "
        f"{100 * push['small']['none@1x0']['target']:.1f}% and "
        f"{100 * push['large']['none@1x0']['target']:.1f}% with no push",
        f"not on offer {whole(home, 'tool@6x1', 'not_offered')} of the time, up from "
        f"{whole(home, 'none@1x0', 'not_offered')}",
        f"rose from 6.4% to {100 * push['small']['random@24x1']['not_offered']:.1f}%",
        f"only {free[0]['wrote_a_call']} of {free[0]['requests']} test requests and Qwen 1.5B in "
        f"{free[1]['wrote_a_call']} of {free[1]['requests']}",
    ]
    text = (ROOT / "README.md").read_text("utf-8")
    assert [phrase for phrase in expected if phrase not in text] == []
    assert all(f["wrote_a_call"] == f["same_name_as_forced"] for f in free)
