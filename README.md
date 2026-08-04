# Qwen3.5 Go Rollout Viewer

A self-contained viewer for five Qwen3.5-9B Go-policy rollouts from optimizer
step 100 of the `v162` five-position experiment.

Open `index.html` directly in a browser. No server or dependencies are needed.

The viewer includes:

- the complete 19x19 board for each position;
- one retained model completion per position;
- the sampled final candidate and its KataGo rank;
- KataGo's top-10 move list;
- top-1, top-3, and top-10 rates across all 96 retained rollouts for each
  position.

## Snapshot

| Position | Sampled move | Rank | Top-1 rate | Top-3 rate |
|---|---:|---:|---:|---:|
| 3265 | D10 | 1 | 100% | 100% |
| 4754 | F5 | 3 | 0% | 99% |
| 2781 | D4 | 2 | 0% | 100% |
| 9060 | D9 | 1 | 100% | 100% |
| 5947 | J11 | 1 | 100% | 100% |

Move quality and explanation quality are separate. KataGo ranks the final
coordinate; it does not validate the accompanying critique. Some critiques are
therefore semantically inconsistent with the side to play even when their final
move is highly ranked.

## Files

- `index.html`: standalone interactive viewer with embedded data.
- `samples.json`: extracted structured data used by the viewer.
- `scripts/build_qwen_rollout_viewer.py`: generator used to build the artifact
  from retained prompt and reward logs.

## Provenance

Run:
`qwen35_shared5_topk16_lr8e5_rank4to10_001_v162_4gpu_cirl_scav_1785781390`

The displayed examples come from the exact retained rollout batch generated at
optimizer step 100.
