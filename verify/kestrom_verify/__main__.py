"""kestrom-verify: check a weight edit on your own machine. Every command but generate and summary writes a JSON report with no
times in it (the same inputs give the same bytes), prints each check as `name: count of total PASS|FAIL`, and exits with status 1 if
one fails. These stop with no report: logits when W fails or the output layer it loads is not the files' (tied otherwise, or other
bytes); compare when its range report did not pass, PROMPTS.json does not fit the range or the outputs, or an edited output records
an event before its first token; compare and measure when the outputs are not of the same prompts; range and logits when the edited
weights have no output layer file of the same size; diff when a tensor name is in two shards, range and logits when one is in two
shards of ORIGINAL; depth when an input does not fit (a duplicate or unknown prompt id, an invalid finish, tokens or events,
a depth T not above the one before it, a missing depth file or score, invalid acceptance or timing fields); any of them when a value
of the report is not a finite number (a NaN or an infinity, as from a NaN logit).
  range ORIGINAL EDITED REPORT.json                        the range of a row edit, read from the bytes: the changed rows of the
                                                           output layer, and every other byte the same (W). Folders of
                                                           safetensors, or GGUF files. With no output layer tensor, the output
                                                           layer is tied to the embedding (in a folder, config.json must say
                                                           so, else it stops): then G1 and G2 check only the sequences and
                                                           prompts that hold no changed id, and count the others
  logits RUNTIME ORIGINAL EDITED INPUTS.json REPORT.json   teacher forcing: the original equal to itself (U0), every logit of an
                                                           unchanged row equal to the original's at every position (G1)
  generate RUNTIME MODEL PROMPTS.json OUT.jsonl [MAX_TOKENS]
                                                           greedy decoding (512 tokens unless given)
  generate gguf MODEL.gguf PROMPTS.json TOKENIZER OUT.jsonl
                                                           greedy decoding with llama-server (TOKENIZER: a Hugging Face folder)
  generate server URL MODEL PROMPTS.json TOKENIZER OUT.jsonl [MAX_TOKENS]
                                                           greedy decoding on a running OpenAI-compatible chat server (mlx-serve,
                                                           vLLM, ...): PROMPTS.json {"id", "messages", "body": request fields};
                                                           the tokens from each logprob's bytes (a byte-level BPE vocabulary),
                                                           which must spell the content (at finish length the last may end inside
                                                           a character); it stops on anything beside the content
                                                           (reasoning, tool calls) or a finish other than stop or length
  compare RANGE.json ORIGINAL.jsonl ORIGINAL2.jsonl EDITED.jsonl TOKENIZER REPORT.json [PROMPTS.json]
                                                           greedy outputs against the range: the original twice the same (U0),
                                                           the edited output the same or first different inside the range (G2).
                                                           RANGE.json "events": the events each edited output records (an
                                                           inference-time edit, as kestrom generate writes them). PROMPTS.json,
                                                           the prompts of the outputs: for a range tied to the embedding only
  measure RUNTIME ORIGINAL EDITED INPUTS.json REPORT.json [ORIGINAL.jsonl ORIGINAL2.jsonl EDITED.jsonl]
                                                           an edit with no guarantee: how much changed (each model whole)
  diff ORIGINAL EDITED REPORT.json [DECLARED.json]         every tensor compared byte for byte; with a declaration, whether every
                                                           change lies inside it (D). No guarantee on the outputs
  container MODEL REPORT.json                              container integrity (trailing bytes, layout anomalies) and chat_template
                                                           extraction for a safetensors folder or GGUF file (C)
  depth bypass BASE1.jsonl BASE2.jsonl LOOPED.jsonl OUTSIDE_IDS.json TOKENIZER REPORT.json
                                                           Tier-1 T=1 bypass audit for looped models: U0, G2, B1 (and B1_logit when
                                                           logit diffs are recorded). TOKENIZER: HF folder or "none"
  depth scaling BASE.jsonl DEPTH_SPEC.json SCORES.json REPORT.json
                                                           depth-by-depth +gain/-regress, neg_transfer_rate, cutoff-free separation,
                                                           telemetry, and monotonicity flags (measured only)
  depth speculative FULL1.jsonl FULL2.jsonl SPECULATIVE.jsonl TOKENIZER REPORT.json
                                                           self-speculative / early-exit exact match audit against full-depth greedy
                                                           outputs: U0 and S1. TOKENIZER: HF folder or "none"
  summary REPORT.json                                      the report in markdown
RUNTIME: mlx (MLX, Apple Silicon) or torch (PyTorch with transformers: CUDA, else MPS, else the CPU), on a folder of safetensors.
Compare the original and the edited model on the same runtime and machine."""
import sys
from functools import partial

from . import call, report, weights


def runtime(kind):
    """The module of a RUNTIME: mlx or torch."""
    import importlib
    if kind not in ("mlx", "torch"):
        raise SystemExit(f"RUNTIME is mlx or torch, not {kind!r}")
    return importlib.import_module({"mlx": ".mlx", "torch": ".pt"}[kind], __package__)


def generate(kind, *args):
    from . import llama, server
    call({"gguf": llama.gen, "server": server.gen}.get(kind) or runtime(kind).gen, args, __doc__)


def compare(range_file, a, a2, e, tokenizer, out, prompts=None):
    from transformers import AutoTokenizer
    report.greedy(range_file, (a, a2, e), AutoTokenizer.from_pretrained(tokenizer).decode, out, prompts)


def logits(kind, *args):
    from . import forward
    call(partial(forward.forced, runtime(kind)), args, __doc__)


def measure(kind, *args):
    from . import forward
    call(partial(forward.measure, runtime(kind)), args, __doc__)


def diff(*args):
    from . import diff as d
    call(d.main, args, __doc__)


def container(*args):
    from . import container as c
    call(c.main, args, __doc__)


def depth(kind, *args):
    from . import depth as d
    sub = {"bypass": d.bypass_cli, "scaling": d.scaling, "speculative": d.speculative_cli}
    if kind not in sub:
        raise SystemExit(__doc__)
    call(sub[kind], args, __doc__)


COMMANDS = {"range": lambda a, b, out: report.finish(out, weights.diff(a, b)), "logits": logits, "generate": generate, "compare": compare,
            "measure": measure, "diff": diff, "container": container, "depth": depth, "summary": lambda path: print(report.summary(path), end="")}


def main():
    cmd, *args = sys.argv[1:] or [None]
    if cmd not in COMMANDS:
        raise SystemExit(__doc__)
    call(COMMANDS[cmd], args, __doc__)


if __name__ == "__main__":
    main()
