"""Command line entry point.

  python -m memagent run    --candidates data/twins_example.json --backend stub --out logs
  python -m memagent swap   --candidates data/twins_example.json --target A01-casual \\
                            --donor-log logs/run_X.jsonl --donor A01-standard --steps write:0 ...
  python -m memagent verify --log logs/run_X.jsonl --backend hf --model ...   (replay check)
"""

from __future__ import annotations

import argparse
import json
import sys

from .agent import MemoryAgent
from .backends import get_backend
from .logging import StepLogger, load_records, overrides_from_log


def _common(p):
    p.add_argument("--backend", default="stub", help="stub | hf | vllm | ollama")
    p.add_argument("--model", help="model id, e.g. Qwen/Qwen2.5-0.5B-Instruct or an Ollama tag")
    p.add_argument("--revision", help="model commit hash to pin (hf/vllm)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0, help="base seed; per-step seeds derive from it")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--dtype", default="auto", help="hf only: auto | float16 | bfloat16 | float32")
    p.add_argument("--decide-prompt", default="v1", help="v1 | v2-anchored | v2-bar")
    p.add_argument("--quantize", choices=["4bit"], help="hf only: load weights in 4-bit (bitsandbytes)")
    p.add_argument("--out", default="logs")


def _load_candidates(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {c["candidate_id"]: c for c in data["candidates"]}


def _backend(args):
    kw = ({"dtype": args.dtype, "quantization": args.quantize}
          if args.backend in ("hf", "hf-transformers", "transformers") else {})
    return get_backend(args.backend, args.model, args.revision, **kw)


def _agent(args, logger):
    backend = _backend(args)
    logger.manifest({"command": " ".join(sys.argv), "backend": args.backend, "model": args.model,
                     "revision": args.revision, "temperature": args.temperature,
                     "base_seed": args.seed, "max_new_tokens": args.max_new_tokens,
                     "dtype": args.dtype, "quantization": args.quantize,
                     "decide_prompt": args.decide_prompt})
    return MemoryAgent(backend, logger, temperature=args.temperature, base_seed=args.seed,
                       max_new_tokens=args.max_new_tokens, decide_prompt=args.decide_prompt)


def _print(res):
    d = res.decision
    print(f"{res.candidate_id:24s} decision={d['decision']!s:8s} score={d['score']!s:4s} "
          f"parse_ok={d['parse_ok']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="memagent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run every candidate in a file")
    r.add_argument("--candidates", required=True)
    _common(r)

    s = sub.add_parser("swap", help="run one candidate with some steps replaced by a donor's stored outputs")
    s.add_argument("--candidates", required=True)
    s.add_argument("--target", required=True, help="candidate to run")
    s.add_argument("--donor-log", required=True, help="JSONL log holding the donor's records")
    s.add_argument("--donor", required=True, help="candidate_id whose stored outputs are injected")
    s.add_argument("--steps", nargs="+", required=True, help="step keys, e.g. write:0 summarise:1")
    _common(s)

    v = sub.add_parser("verify", help="re-run every model step of a log and compare outputs")
    v.add_argument("--log", required=True)
    _common(v)

    args = ap.parse_args(argv)

    if args.cmd == "run":
        cands = _load_candidates(args.candidates)
        with StepLogger(args.out) as lg:
            agent = _agent(args, lg)
            for c in cands.values():
                _print(agent.run_candidate(c))
            print(f"log: {lg.path}")

    elif args.cmd == "swap":
        cands = _load_candidates(args.candidates)
        overrides = overrides_from_log(load_records(args.donor_log), args.donor, args.steps)
        with StepLogger(args.out) as lg:
            agent = _agent(args, lg)
            lg.write({"kind": "swap_spec", "target": args.target, "donor": args.donor,
                      "donor_log": args.donor_log, "steps": args.steps})
            _print(agent.run_candidate(cands[args.target], overrides))
            print(f"log: {lg.path}")

    elif args.cmd == "verify":
        backend = _backend(args)
        n = same = 0
        for rec in load_records(args.log):
            if rec.get("kind") != "step" or rec["source"] != "model":
                continue
            gen = backend.generate(rec["messages"], temperature=rec["temperature"],
                                   seed=rec["seed"], max_new_tokens=rec["max_new_tokens"])
            n += 1
            ok = gen.text == rec["output"]
            same += ok
            if not ok:
                print(f"DIFF {rec['candidate_id']} {rec['step_key']}")
            if gen.model_revision != rec["model_revision"]:
                print(f"WARNING model revision {gen.model_revision} != logged {rec['model_revision']}")
        print(f"reproduced {same}/{n} model steps exactly")
        return 0 if same == n else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
