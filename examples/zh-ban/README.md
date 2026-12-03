# Ban Chinese tokens in Qwen3.5-9B's weights (tier 1)

Qwen3.5-9B sometimes mixes Chinese into Japanese answers. This example sets the output-layer rows of the listed tokens (token ids of
Qwen3.5) to one fixed row (`row.npy`), made so that a banned logit is at most -100 at every answer position it was measured on, and
checks that nothing else changed. There are two lists:

- `list.txt`, the default: 21,601 tokens holding a han character outside JIS X 0213. Japanese is written within JIS X 0213, so this
  list bans no Japanese word.
- `list-wk.txt`, the wide list: those and 3,842 tokens of Chinese words, 25,443 in all. It removes more of the mixing, but some of
  these tokens are also pieces of correct Japanese words (八年, 第十三, 服務, 行李, 情況, 允許), and a model edited with it fails to
  write them. Check the words your texts must contain before you use it (below).

```sh
pip install "./verify[mlx]" "./edit[mlx]"   # from the repository root, in a virtual environment
sh examples/zh-ban/run.sh PATH/TO/Qwen3.5-9B questions.txt                              # list.txt
sh examples/zh-ban/run.sh PATH/TO/Qwen3.5-9B questions.txt examples/zh-ban/list-wk.txt  # the wide list
```

The reports go to `examples/zh-ban/out/list/` (or `out/list-wk/`). What they should show: `range` W 16 of 16 (every file the same
but the listed rows, 21,601 or 25,443); `greedy` U0 and G2 for every prompt; `logits` W 16 of 16, and U0 and G1 for every sequence.
Rebuild any of them and compare with `cmp`.

## Results

400 Japanese prompts: the 100 native Japanese prompts of the Language Confusion Benchmark, ELYZA-tasks-100, and 200 JMMLU questions
outside medicine; sampled with the model card's settings (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, 1,024 tokens).
Mixing = share of answers with a kanji outside JIS X 0213 or a Chinese word that two readers, not told which model wrote it, both
read as Chinese.

| List | Mixing (MLX, BF16) | JMMLU accuracy | Japanese sentences it fails to copy | Banned Japanese words per 10,000 characters of law (estimated) |
|---|---|---|---|---|
| none | 0.1225 | 0.715 | — | — |
| `list.txt` | 0.0225 | 0.77 | 0 of 96 | 0 |
| `list-wk.txt` | 0 | 0.755 | 72 of 96 | 0.58 |

- The copy test: 100 Japanese sentences (24 from five Japanese laws, the rest from Wikipedia) that use tokens of `list-wk.txt` inside
  words two readers read as Japanese. The original copied 96 of them exactly. A token counts as banned for Japanese when at least
  half of the sentences using it are lost; the estimate counts those tokens in the laws.
- `list-wk.txt` in llama.cpp, Q4_K_M quantized after the edit (no imatrix), the same 400 prompts: mixing 0.155 → 0.0025, JMMLU
  accuracy 0.765 → 0.79. `range` W, `compare` U0 and G2 passed.
- With `list-wk.txt` the edited model generated 0.9994 times as many tokens per second as the original (MLX, 20 prompts, 256 tokens).
  The edit took 4 s, `range` 45 s.
- In 30 answers of the model edited with `list-wk.txt`, read in full: no Chinese word we could find outside the list; one Korean word
  and one Thai word. A token ban cannot stop a language whose characters the list does not hold.

The earlier list of this example, 25,451 tokens (`list-wk.txt` and 是 拉 批 械 肯 沃 椅 該), on 300 medical prompts with the same
settings: mixing 0.32 → 0.0067 (MLX), 0.273 → 0.0067 (llama.cpp BF16), 0.263 → 0.010 (Q4_K_M quantized after the edit); JMMLU accuracy
0.685 → 0.69, 0.715 → 0.730 and 0.665 → 0.665. The edited weights are not published; `run.sh` rebuilds them from the original.

## How the row and the lists were made

The row: `kestrom rows ban-row` on the model's own answers, so that a banned logit is at most -100 at every answer position measured
(it reads the input of the output layer; the second half of the answers is held out).

The lists: `list.py`. (1) the tokens holding a han character outside JIS X 0213; (2) tokens of Chinese words: tokens holding han and
no kana, seen at least 20 times in Chinese Wikipedia articles and at most 1/100 as often in Japanese ones (general articles plus
medical ones), less the strings of `EXCLUDE` (15 read as Japanese in Qwen3.5-9B's answers, and the 8 one-character tokens of (2) in
the Joyo kanji table). `list.txt` is (1); `list-wk.txt` is (1) and (2).

Another model's lists: `list.py` makes them from that model's tokenizer by the same rules, (2) on the same two Wikipedia shards
(`wikimedia/wikipedia`, `20231101.ja/train-00000-of-00015.parquet` and `20231101.zh/train-00002-of-00006.parquet`). With
Qwen3.5-9B's tokenizer it gives `list.txt` and `list-wk.txt` byte for byte. The rules of (2) were tuned on Qwen3.5-9B; for another
tokenizer, read its list again.

```sh
python examples/zh-ban/list.py MODEL list-MODEL.txt                              # (1)
python examples/zh-ban/list.py MODEL list-wk-MODEL.txt ja.parquet zh.parquet     # (1) and (2)
kestrom rows ban MODEL MODEL list-MODEL.txt id:N edited   # N: a row no token reaches, such as the first past the tokenizer's vocabulary
```

On GLM-4-9B-0414 (BF16, MLX), with the rules of the earlier list (before the 8 Joyo kanji): the list had 13,937 tokens (11,478 and
2,459), and the row was `id:151343`. `range`, `greedy` and `logits` passed. On 60 prompts sampled with transformers' defaults
(temperature 1.0, top-k 50), a banned token was in the top 20 at 18,562 of 53,299 positions before the edit and at none of 55,021
after; it wrote none. Mixing went 44/60 → 4/60. Of the 4, read by hand, one was Japanese (埃, dust), and the other 3 wrote a Chinese
character through byte pieces. Banning rows cannot stop those: the same byte pieces also write Japanese characters.

## Quantization

Quantize after the edit, with the tools of the runtime: the edit needs an output layer whose row is one token's bytes (BF16,
MLX's own quantization, GGUF), while a quantization that mixes rows (packed or rotated across the output dimension) has no such row.
The ban held through Q4_K_M in llama.cpp (above, measured with `list-wk.txt`); other quantizations are not measured. In llama.cpp,
edit the BF16 GGUF, then quantize the original and the edited file with the same tool and type (from the repository root, after
`run.sh`; for the wide list, write `list-wk` for `list`):

```sh
kestrom rows ban Qwen3.5-9B-BF16.gguf PATH/TO/Qwen3.5-9B examples/zh-ban/list.txt examples/zh-ban/row.npy out/edited-BF16.gguf
llama-quantize Qwen3.5-9B-BF16.gguf out/base-Q4_K_M.gguf Q4_K_M
llama-quantize out/edited-BF16.gguf out/edited-Q4_K_M.gguf Q4_K_M
kestrom-verify range out/base-Q4_K_M.gguf out/edited-Q4_K_M.gguf out/range-q4.json
kestrom-verify generate gguf out/base-Q4_K_M.gguf examples/zh-ban/out/list/prompts.json PATH/TO/Qwen3.5-9B out/q4-base.jsonl
kestrom-verify generate gguf out/base-Q4_K_M.gguf examples/zh-ban/out/list/prompts.json PATH/TO/Qwen3.5-9B out/q4-base2.jsonl
kestrom-verify generate gguf out/edited-Q4_K_M.gguf examples/zh-ban/out/list/prompts.json PATH/TO/Qwen3.5-9B out/q4-edited.jsonl
kestrom-verify compare out/range-q4.json out/q4-base.jsonl out/q4-base2.jsonl out/q4-edited.jsonl PATH/TO/Qwen3.5-9B out/greedy-q4.json
```

