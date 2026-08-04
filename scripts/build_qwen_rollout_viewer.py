#!/usr/bin/env python3
"""Build a self-contained Go-board viewer for retained Qwen rollout records."""

from __future__ import annotations

import argparse
import collections
import html
import json
from pathlib import Path


PER_RANK_RECORDS_PER_STEP = 120


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--rewards-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_board(prompt: str) -> list[list[int]]:
    marker = "Board matrix, top row first:\n"
    tail = prompt.split(marker, 1)[1]
    rows = []
    for line in tail.splitlines():
        fields = line.split()
        if len(fields) != 19 or any(field not in {"-1", "0", "1"} for field in fields):
            break
        rows.append([int(field) for field in fields])
    if len(rows) != 19:
        raise ValueError(f"Expected 19 board rows, found {len(rows)}")
    return rows


def rank_bucket(rank: int | None) -> str:
    if rank == 1:
        return "Top 1"
    if isinstance(rank, int) and rank <= 3:
        return f"Top 3 (rank {rank})"
    if isinstance(rank, int) and rank <= 10:
        return f"Top 10 (rank {rank})"
    return "Outside top 10"


def collect_step(rewards_dir: Path, step: int) -> dict[str, list[dict]]:
    by_position: dict[str, list[dict]] = collections.defaultdict(list)
    start = (step - 1) * PER_RANK_RECORDS_PER_STEP
    stop = step * PER_RANK_RECORDS_PER_STEP
    for path in sorted(rewards_dir.glob("rank*.jsonl")):
        records = load_jsonl(path)[start:stop]
        for record in records:
            by_position[record["position_id"]].append(record)
    return by_position


def choose_representative(records: list[dict]) -> dict:
    ranked = [record for record in records if isinstance(record.get("candidate_rank"), int)]
    pool = ranked or records
    modal_move = collections.Counter(record.get("move") for record in pool).most_common(1)[0][0]
    candidates = [record for record in pool if record.get("move") == modal_move]
    return next((record for record in candidates if record.get("selected_for_train")), candidates[0])


def build_payload(prompts: list[dict], by_position: dict[str, list[dict]], step: int) -> dict:
    prompt_by_id = {record["position_id"]: record for record in prompts}
    positions = []
    for position_id, records in by_position.items():
        prompt = prompt_by_id[position_id]
        sample = choose_representative(records)
        total = len(records)
        top1 = sum(record.get("candidate_rank") == 1 for record in records)
        top3 = sum(
            isinstance(record.get("candidate_rank"), int) and record["candidate_rank"] <= 3
            for record in records
        )
        top10 = sum(
            isinstance(record.get("candidate_rank"), int) and record["candidate_rank"] <= 10
            for record in records
        )
        positions.append(
            {
                "position_id": position_id,
                "short_id": position_id.split("-", 1)[0],
                "move_number": prompt["move_number"],
                "to_play": prompt["to_play"],
                "board": parse_board(prompt["prompt"]),
                "top10_moves": prompt["top10_moves"],
                "target_move": prompt["target_move"],
                "sample": {
                    "completion": sample["completion"],
                    "move": sample["move"],
                    "rank": sample.get("candidate_rank"),
                    "bucket": rank_bucket(sample.get("candidate_rank")),
                    "reward": sample["reward"],
                    "selected_for_train": sample["selected_for_train"],
                },
                "snapshot": {
                    "rollouts": total,
                    "top1_count": top1,
                    "top3_count": top3,
                    "top10_count": top10,
                    "top1_rate": top1 / total,
                    "top3_rate": top3 / total,
                    "top10_rate": top10 / total,
                },
            }
        )
    positions.sort(key=lambda item: prompts.index(prompt_by_id[item["position_id"]]))
    return {
        "title": "Qwen3.5-9B five-position rollout viewer",
        "run": "qwen35_shared5_topk16_lr8e5_rank4to10_001_v162_4gpu_cirl_scav_1785781390",
        "checkpoint": 100,
        "rollout_step": step,
        "provenance": (
            "Exact retained rollout batch generated at optimizer step 100."
        ),
        "positions": positions,
    }


def render(payload: dict) -> str:
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    title = html.escape(payload["title"])
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  :root {{ color-scheme: light; --ink:#172019; --muted:#657068; --line:#d5d9d5; --paper:#f7f8f5; --panel:#fff; --wood:#d9a75e; --accent:#176a52; --red:#b53b32; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--paper); color:var(--ink); font:15px/1.5 ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
  header {{ padding:22px 28px 17px; border-bottom:1px solid var(--line); background:#fff; }}
  h1 {{ margin:0 0 4px; font-size:22px; letter-spacing:0; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  nav {{ display:flex; gap:6px; padding:12px 28px; overflow:auto; border-bottom:1px solid var(--line); background:#fff; }}
  nav button {{ border:1px solid var(--line); background:#fff; color:var(--ink); padding:7px 11px; border-radius:6px; cursor:pointer; white-space:nowrap; }}
  nav button.active {{ background:var(--ink); color:#fff; border-color:var(--ink); }}
  main {{ display:grid; grid-template-columns:minmax(420px,0.95fr) minmax(440px,1.05fr); gap:22px; padding:22px 28px 30px; max-width:1460px; margin:auto; }}
  .board-panel,.text-panel {{ min-width:0; }}
  .board-wrap {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; }}
  svg {{ width:100%; height:auto; display:block; }}
  .meta {{ display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-top:12px; }}
  .metric {{ border:1px solid var(--line); background:#fff; padding:9px 10px; border-radius:6px; }}
  .metric span {{ display:block; color:var(--muted); font-size:11px; text-transform:uppercase; }}
  .metric strong {{ font-size:17px; }}
  .heading {{ display:flex; align-items:flex-start; justify-content:space-between; gap:12px; margin-bottom:12px; }}
  h2 {{ margin:0; font-size:20px; }}
  .badge {{ border-radius:999px; padding:4px 9px; background:#dcefe8; color:#145843; font-weight:650; white-space:nowrap; }}
  .targets {{ background:#fff; border:1px solid var(--line); border-radius:8px; padding:13px 14px; margin-bottom:12px; }}
  .targets b {{ display:block; font-size:12px; color:var(--muted); margin-bottom:7px; text-transform:uppercase; }}
  .moves {{ display:flex; flex-wrap:wrap; gap:5px; }}
  .move {{ border:1px solid var(--line); border-radius:4px; padding:3px 7px; background:#fafafa; }}
  .move.pred {{ border-color:var(--accent); color:var(--accent); font-weight:700; }}
  pre {{ margin:0; white-space:pre-wrap; overflow-wrap:anywhere; background:#fff; border:1px solid var(--line); border-radius:8px; padding:17px; font:14px/1.62 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
  .note {{ margin-top:12px; color:var(--muted); font-size:12px; }}
  @media (max-width:900px) {{ main {{ grid-template-columns:1fr; padding:18px; }} header,nav {{ padding-left:18px; padding-right:18px; }} }}
</style>
</head>
<body>
<header><h1>{title}</h1><div class="sub" id="provenance"></div></header>
<nav id="tabs"></nav>
<main>
  <section class="board-panel">
    <div class="board-wrap"><svg id="board" viewBox="0 0 620 620" aria-label="Go board"></svg></div>
    <div class="meta" id="metrics"></div>
  </section>
  <section class="text-panel">
    <div class="heading"><div><h2 id="position-title"></h2><div class="sub" id="position-meta"></div></div><div class="badge" id="bucket"></div></div>
    <div class="targets"><b>KataGo top 10</b><div class="moves" id="targets"></div></div>
    <pre id="completion"></pre>
    <div class="note">The red ring marks the sampled final candidate. Snapshot percentages use all 96 retained rollouts for this position.</div>
  </section>
</main>
<script id="data" type="application/json">{data}</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent); let active=0;
const cols='ABCDEFGHJKLMNOPQRST'.split('');
function el(name,attrs={{}}){{const n=document.createElementNS('http://www.w3.org/2000/svg',name);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);return n;}}
function drawBoard(p){{
  const svg=document.getElementById('board'); svg.innerHTML=''; const pad=42, gap=29.75, end=pad+18*gap;
  svg.append(el('rect',{{x:12,y:12,width:596,height:596,rx:6,fill:'#d9a75e'}}));
  for(let i=0;i<19;i++){{const q=pad+i*gap;svg.append(el('line',{{x1:pad,y1:q,x2:end,y2:q,stroke:'#574328','stroke-width':1.2}}));svg.append(el('line',{{x1:q,y1:pad,x2:q,y2:end,stroke:'#574328','stroke-width':1.2}}));
    let tx=el('text',{{x:q,y:24,'text-anchor':'middle','font-size':12,fill:'#3a2d1d'}});tx.textContent=cols[i];svg.append(tx);
    let ty=el('text',{{x:24,y:q+4,'text-anchor':'middle','font-size':12,fill:'#3a2d1d'}});ty.textContent=19-i;svg.append(ty);
  }}
  for(const r of [3,9,15])for(const c of [3,9,15])svg.append(el('circle',{{cx:pad+c*gap,cy:pad+r*gap,r:3.2,fill:'#4a3924'}}));
  p.board.forEach((row,r)=>row.forEach((v,c)=>{{if(!v)return;svg.append(el('circle',{{cx:pad+c*gap,cy:pad+r*gap,r:13,fill:v===1?'#111':'#f6f6f2',stroke:v===1?'#000':'#aaa','stroke-width':1.2}}));}}));
  const move=p.sample.move, c=cols.indexOf(move[0]), r=19-Number(move.slice(1));
  if(c>=0&&r>=0&&r<19){{svg.append(el('circle',{{cx:pad+c*gap,cy:pad+r*gap,r:16,fill:'none',stroke:'#b53b32','stroke-width':4}}));let t=el('text',{{x:pad+c*gap,y:pad+r*gap+4,'text-anchor':'middle','font-size':11,'font-weight':800,fill:'#b53b32'}});t.textContent=move;svg.append(t);}}
}}
function pct(v){{return (100*v).toFixed(v===1?0:1)+'%';}}
function render(i){{active=i;const p=data.positions[i];document.querySelectorAll('nav button').forEach((b,j)=>b.classList.toggle('active',j===i));drawBoard(p);
 document.getElementById('position-title').textContent=p.short_id+' · '+p.sample.move;
 document.getElementById('position-meta').textContent='Move '+p.move_number+' · '+(p.to_play==='B'?'Black':'White')+' to play · sampled reward '+p.sample.reward;
 document.getElementById('bucket').textContent=p.sample.bucket;
 document.getElementById('completion').textContent=p.sample.completion;
 document.getElementById('targets').innerHTML=p.top10_moves.map((m,j)=>`<span class="move ${{m===p.sample.move?'pred':''}}">${{j+1}}. ${{m}}</span>`).join('');
 document.getElementById('metrics').innerHTML=`<div class="metric"><span>Top 1</span><strong>${{pct(p.snapshot.top1_rate)}}</strong></div><div class="metric"><span>Top 3</span><strong>${{pct(p.snapshot.top3_rate)}}</strong></div><div class="metric"><span>Top 10</span><strong>${{pct(p.snapshot.top10_rate)}}</strong></div>`;
}}
document.getElementById('provenance').textContent=data.provenance;
const tabs=document.getElementById('tabs');data.positions.forEach((p,i)=>{{const b=document.createElement('button');b.textContent=p.short_id+' · '+p.sample.move;b.onclick=()=>render(i);tabs.appendChild(b);}});render(0);
</script>
</body></html>"""


def main() -> None:
    args = parse_args()
    payload = build_payload(load_jsonl(args.prompts), collect_step(args.rewards_dir, args.step), args.step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.samples_output.write_text(json.dumps(payload, indent=2) + "\n")
    args.output.write_text(render(payload))
    print(f"Wrote {args.output}")
    print(f"Wrote {args.samples_output}")


if __name__ == "__main__":
    main()
