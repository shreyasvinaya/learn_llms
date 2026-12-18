# L09 · SFT Data: Chat Templates, Loss Masking, Packing

## Goal

Turn chat conversations into SFT (supervised fine-tuning) training tensors, the way real post-training pipelines do:

- render messages with a ChatML template (`<|im_start|>role\n...<|im_end|>\n`, the Qwen format),
- set labels to `-100` on every token the model should not learn to say (system, user, role headers), so the loss covers assistant replies and their closing `<|im_end|>` only,
- pack many short examples into fixed-length rows, with position ids that restart per document and a block-causal mask, so packed examples never see each other,
- compute the next-token loss over trained tokens only.

The key test: a tiny attention model gives the **same logits and the same loss** on a packed row as on each document alone.

## Read first

- **M15** · Supervised Fine-Tuning and PEFT (chat templates, loss masking, packing).
- **D10** · Instruction and SFT Data (formats, multi-turn, system prompts).
- **D09** · Long-Context and Mid-Training Data (packing, document masking, cross-document attention).

## Files

- `labs/l09_sft/exercise.py`: your file. Fill in every `NotImplementedError`.
- `labs/l09_sft/solution.py`: the reference.
- `tests/labs/test_l09_sft.py`: the tests.

`ByteTokenizer` is given: ids `0..255` are UTF-8 bytes, and `<|im_start|>`, `<|im_end|>`, `<|pad|>` are single special ids (256, 257, 258).

## Steps

1. `render_chat`: one `f"<|im_start|>{role}\n{content}<|im_end|>\n"` per message; optional `<|im_start|>assistant\n` at the end.
2. `tokenize_with_labels`: per message, encode header, `content + <|im_end|>`, and `\n` separately. Labels copy the ids only for assistant content plus `<|im_end|>`; everything else is `-100`. The ids must equal `tok.encode(render_chat(messages))`.
3. `pack_sequences`: greedy, in order. Per row return `input_ids`, `labels`, `position_ids` (restart at 0 per document), `doc_ids` (`-1` for padding). Set the label of each document's first token to `-100` (it would be predicted from the previous document).
4. `block_causal_mask`: `True` where key `j <= i` and both tokens are in the same document.
5. `sft_loss`: shift by one (`logits[:, :-1]` vs `labels[:, 1:]`), cross-entropy with `ignore_index=-100`, mean over all trained tokens.

## Run

```bash
uv run pytest tests/labs/test_l09_sft.py -q                      # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l09_sft.py -q  # your attempt
```

## Stretch goals

- Replace the dense `(seq, seq)` mask with `cu_seqlens` (cumulative sequence lengths) in the format FlashAttention's varlen kernels take, and check it gives the same result.
- Use best-fit-decreasing packing instead of greedy in-order packing. Measure the padding fraction on 1,000 random-length examples.
- Compare "mean over all tokens in the batch" with "mean per sequence, then mean over sequences". Which one gives long answers more weight?
- Load a real tokenizer's chat template (for example Qwen or Llama 3) and check your label mask against TRL's `assistant_only_loss`.
