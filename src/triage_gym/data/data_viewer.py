"""Browse SFT episodes in one self-contained HTML page, with the loss mask shown.

    uv run python -m triage_gym.data.data_viewer data/sft-think-v5.jsonl --out viewer/think-v5.html
    open viewer/think-v5.html        # no server needed, just a browser

Each episode is rendered exactly as `train.per_turn_examples` renders it for the trainer: the chat template's
text, split into **masked** parts (system prompt, tool schemas, patient replies, which the model only reads)
and **trained** parts (each assistant turn, the only text that carries loss). Trained text is green.

Filters: free text, condition, gold level, final level, outcome (correct / under- / over-triage), number of
questions, reward, and whether the episode asked for vitals, tests or an exam. Gold level, acceptable levels
and the case's facts come from the case YAML (looked up by case id in `--cases`), so you can see what the
agent could have asked and did not.

Needs the model's tokenizer (`--tokenizer`, default Qwen/Qwen3.5-2B) for the chat template and token counts.
"""

from __future__ import annotations

# ruff: noqa: E501
import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CASE_DIRS = [
    "cases/seed-v6",
    "cases/seed-v6-dev",
    "cases/train-v5",
    "cases/dev-v5",
    "cases/train-v4",
    "cases/train-v3",
    "cases/train-v2",
    "cases/train",
    "cases/dev",
]

# Question topics, matched on the question text. Rough keywords, for filtering only.
TOPICS = {
    "vitals": r"blood pressure|pulse|heart rate|oxygen|saturation|temperature|readings|vital",
    "tests": r"\btests?\b|blood test|scan|ecg|x-ray|results|\blabs?\b",
    "exam": r"examin|doctor|nurse|paramedic|\bexam\b|findings",
}
RANK = {"emergency": 0, "urgent": 1, "routine": 2, "self_care": 3}


def load_cases(dirs: list[str]) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for d in dirs:
        for f in Path(d).glob("*.yaml"):
            y = yaml.safe_load(f.read_text())
            if isinstance(y, dict) and "id" in y:
                cases[str(y["id"])] = y
    return cases


def condition_of(case_id: str) -> str:
    return re.sub(r"-\d+$", "", case_id)


def outcome(level: str | None, case: dict[str, Any] | None) -> str:
    if level is None:
        return "no decision"
    if case is None:
        return "unknown"
    acceptable = case.get("acceptable") or [case["disposition"]]
    if level in acceptable:
        return "correct"
    ranks = [RANK[a] for a in acceptable]
    return "over" if RANK[level] < min(ranks) else "under"


def render_segments(
    row: dict[str, Any], tokenizer: Any, thinking: bool
) -> tuple[list[list[str]], dict[str, int]]:
    """Split the full chat-template text into ["m"|"t", text] segments and count tokens.

    Uses the same prompt/completion split as the trainer, so what is green here is what gets loss.
    """
    msgs, tools = row["messages"], row.get("tools")
    kw = {"tools": tools, "tokenize": False, "enable_thinking": thinking}
    segs: list[list[str]] = []
    pos = 0
    trained = prompt_read = 0
    for k, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt = tokenizer.apply_chat_template(msgs[:k], add_generation_prompt=True, **kw)
        full = tokenizer.apply_chat_template(msgs[: k + 1], add_generation_prompt=False, **kw)
        if not full.startswith(prompt):
            raise ValueError(f"template is not prefix-stable at turn {k} of {row.get('case_id')}")
        if len(prompt) < pos:  # an earlier render is not a prefix of this one: show what the trainer sees
            segs.append(["m", f"\n[template re-rendered earlier turns here, cut at turn {k}]\n"])
        else:
            segs.append(["m", prompt[pos:]])
        completion = full[len(prompt) :]
        segs.append(["t", completion])
        pos = len(full)
        trained += len(tokenizer(completion).input_ids)
        prompt_read += len(tokenizer(prompt).input_ids)
    tail = tokenizer.apply_chat_template(msgs, add_generation_prompt=False, **kw)
    if len(tail) > pos:
        segs.append(["m", tail[pos:]])
    return segs, {"trained": trained, "read": prompt_read + trained}


def episode_record(
    row: dict[str, Any], tokenizer: Any, cases: dict[str, dict[str, Any]], thinking: bool
) -> dict[str, Any]:
    msgs = row["messages"]
    asks, level, advice = [], None, ""
    for m in msgs:
        for c in m.get("tool_calls", []) if m["role"] == "assistant" else []:
            f = c["function"]
            args = f["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if f["name"] == "ask":
                asks.append(args["question"])
            else:
                level, advice = args.get("level"), args.get("advice", "")
    case = cases.get(row["case_id"])
    segs, counts = render_segments(row, tokenizer, thinking)
    opening = next((m["content"] for m in msgs if m["role"] == "user"), "")
    return {
        "id": row["case_id"],
        "cond": condition_of(row["case_id"]),
        "persona": row.get("persona", ""),
        "reward": row.get("reward"),
        "opening": opening,
        "asks": asks,
        "n_asks": len(asks),
        "level": level,
        "advice": advice,
        "gold": case["disposition"] if case else None,
        "acceptable": (case.get("acceptable") if case else None) or [],
        "outcome": outcome(level, case),
        "topics": [t for t, p in TOPICS.items() if any(re.search(p, q, re.I) for q in asks)],
        "facts": [
            {
                "kind": f["kind"],
                "text": f["text"],
                "reveal": f["reveal"],
                "unlocked_by": f.get("unlocked_by", ""),
            }
            for f in (case["facts"] if case else [])
        ],
        "rationale": case.get("rationale", "") if case else "",
        "segs": segs,
        "trained_tokens": counts["trained"],
        "read_tokens": counts["read"],
    }


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
:root{--bg:#fff;--fg:#1c2330;--mut:#667;--line:#dde;--card:#f6f7fa;--tr:#d9f2de;--trb:#7cc58a;--bad:#c0392b;--ok:#1e8449}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e4e8ee;--mut:#99a;--line:#2b303a;--card:#1c2028;--tr:#1d3a27;--trb:#3f8d56;--bad:#ef7b6e;--ok:#5fcf8c}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;z-index:2}
h1{font-size:16px;margin:0 0 8px}
.filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
input,select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px 6px;font:inherit}
main{padding:12px 16px;max-width:1100px;margin:auto}
.row{border:1px solid var(--line);border-radius:8px;margin:8px 0;background:var(--card)}
.row>summary{cursor:pointer;padding:8px 10px;display:flex;gap:10px;flex-wrap:wrap;align-items:baseline}
.tag{font-size:12px;padding:1px 6px;border-radius:10px;border:1px solid var(--line)}
.ok{color:var(--ok)}.under{color:var(--bad);font-weight:600}.over{color:#b9770e}
.body{padding:0 12px 12px}
pre{white-space:pre-wrap;word-break:break-word;margin:0;font:12px/1.5 ui-monospace,monospace}
.m{color:var(--mut)}.t{background:var(--tr);border-left:3px solid var(--trb);padding:2px 4px;display:block}
.sys{border:1px dashed var(--line);border-radius:6px;padding:4px 8px;margin:6px 0}
.facts td,.facts th{padding:2px 8px 2px 0;text-align:left;vertical-align:top;font-size:12px}
.legend{color:var(--mut);font-size:12px}
button{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}
</style></head><body>
<header><h1>__TITLE__ <span id="count" class="legend"></span></h1>
<div class="filters">
<input id="q" placeholder="search text" size="18">
<select id="cond"><option value="">all conditions</option></select>
<select id="gold"><option value="">gold: any</option><option>emergency</option><option>urgent</option><option>routine</option><option>self_care</option></select>
<select id="out"><option value="">outcome: any</option><option value="correct">correct</option><option value="under">under-triaged</option><option value="over">over-triaged</option></select>
asks <input id="amin" type="number" min="0" value="0" style="width:52px"> to <input id="amax" type="number" min="0" value="99" style="width:52px">
<label><input type="checkbox" id="nov"> never asked vitals/tests/exam</label>
<select id="sort"><option value="">file order</option><option value="asks">fewest asks</option><option value="-asks">most asks</option><option value="reward">lowest reward</option></select>
<button id="prev">&lt;</button><span id="pg"></span><button id="next">&gt;</button>
</div>
<div class="legend"><span class="t" style="display:inline">green = trained (loss)</span> &nbsp; <span class="m">grey = masked: read only, no loss</span></div>
</header><main id="list"></main>
<script>
const D=__DATA__;const PER=40;let page=0,view=[];
const $=id=>document.getElementById(id);
[...new Set(D.map(e=>e.cond))].sort().forEach(c=>$('cond').add(new Option(c,c)));
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function apply(){const q=$('q').value.toLowerCase(),c=$('cond').value,g=$('gold').value,o=$('out').value,a=+$('amin').value,b=+$('amax').value,nov=$('nov').checked;
view=D.filter(e=>(!c||e.cond==c)&&(!g||e.gold==g)&&(!o||e.outcome==o)&&e.n_asks>=a&&e.n_asks<=b&&(!nov||!e.topics.length)&&(!q||(e.id+e.persona+e.opening+e.asks.join(' ')+e.advice).toLowerCase().includes(q)));
const s=$('sort').value;if(s=='asks')view.sort((x,y)=>x.n_asks-y.n_asks);if(s=='-asks')view.sort((x,y)=>y.n_asks-x.n_asks);if(s=='reward')view.sort((x,y)=>x.reward-y.reward);
page=0;draw()}
function body(e){let h='<div class="body">';
h+='<p><b>Opening:</b> '+esc(e.opening)+'</p>';
h+='<p><b>Gold:</b> '+e.gold+' (acceptable: '+e.acceptable.join(', ')+') &nbsp; <b>Decided:</b> '+e.level+' &nbsp; <b>Trained tokens:</b> '+e.trained_tokens+' of '+e.read_tokens+' read ('+(100*e.trained_tokens/e.read_tokens).toFixed(0)+'%)</p>';
h+='<p class="legend">'+esc(e.rationale)+'</p>';
e.segs.forEach((s,i)=>{if(i==0){h+='<details class="sys"><summary class="legend">system prompt, tool schemas and opening (masked)</summary><pre class="m">'+esc(s[1])+'</pre></details>'}else h+='<pre class="'+s[0]+'">'+esc(s[1])+'</pre>'});
h+='<details><summary>case facts the patient could give (what the agent could ask about)</summary><table class="facts"><tr><th>kind<th>fact<th>unlocked by</tr>'+e.facts.map(f=>'<tr><td>'+f.kind+'<td>'+esc(f.text)+'<td>'+esc(f.unlocked_by)+'</tr>').join('')+'</table></details></div>';return h}
function draw(){const n=view.length,pages=Math.max(1,Math.ceil(n/PER));$('count').textContent=n+' of '+D.length+' episodes';$('pg').textContent=(page+1)+' / '+pages;
$('list').innerHTML='';view.slice(page*PER,(page+1)*PER).forEach(e=>{const d=document.createElement('details');d.className='row';
d.innerHTML='<summary><b>'+esc(e.id)+'</b><span class="tag">gold '+e.gold+'</span><span class="tag '+e.outcome+'">'+e.level+' ('+e.outcome+')</span><span class="tag">'+e.n_asks+' asks</span><span class="tag">'+esc(e.persona||'')+'</span><span class="tag">reward '+(e.reward??'?')+'</span><span class="legend">'+e.topics.join(', ')+'</span></summary>';
d.addEventListener('toggle',()=>{if(d.open&&!d.querySelector('.body'))d.insertAdjacentHTML('beforeend',body(e))});$('list').appendChild(d)})}
['q','cond','gold','out','amin','amax','nov','sort'].forEach(i=>$(i).addEventListener('input',apply));
$('prev').onclick=()=>{if(page>0){page--;draw()}};$('next').onclick=()=>{if((page+1)*PER<view.length){page++;draw()}};apply();
</script></body></html>"""


def build(
    path: Path, out: Path, tokenizer: Any, cases: dict[str, dict[str, Any]], thinking: bool | None
) -> int:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if thinking is None:  # data with reasoning is trained and shown with thinking on, as train.py does
        thinking = any("reasoning_content" in m for r in rows for m in r["messages"])
    recs = [episode_record(r, tokenizer, cases, thinking) for r in rows]
    html = PAGE.replace("__TITLE__", path.name).replace("__DATA__", json.dumps(recs).replace("</", "<\\/"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return len(recs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, nargs="+", help="SFT jsonl files; one HTML page per file")
    ap.add_argument(
        "--out", type=Path, help="output file (one input) or directory (several); default viewer/"
    )
    ap.add_argument("--cases", nargs="*", default=DEFAULT_CASE_DIRS, help="case directories for gold labels")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--thinking", choices=["auto", "on", "off"], default="auto")
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    cases = load_cases(args.cases)
    think = {"auto": None, "on": True, "off": False}[args.thinking]
    for p in args.data:
        if len(args.data) == 1 and args.out and args.out.suffix == ".html":
            out = args.out
        else:
            out = (args.out or Path("viewer")) / (p.stem + ".html")
        n = build(p, out, tok, cases, think)
        print(f"{p}: {n} episodes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
