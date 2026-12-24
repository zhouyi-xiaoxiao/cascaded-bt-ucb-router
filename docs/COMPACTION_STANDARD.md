# Portable Context Compaction Standard

This specification keeps summaries useful across clients and avoids changing the reusable prompt prefix.

## Estimation

Estimate ASCII text at roughly four characters per token and CJK text at roughly 1.15 tokens per character. Structured values are estimated recursively. Attachments should be charged by the adapter before routing.

## Trigger and retention

A compactor triggers at a configurable fraction of the context limit. It keeps the system prefix and a recent tail of complete conversational steps. An assistant tool-call message stays with its tool results. The retained tail is capped by both step count and token ratio, but the last step is always kept.

## Summary request

The summary request asks for facts, decisions, constraints, and unresolved work. It sets a low temperature, disables tool choice, and uses a zero thinking budget. Summaries containing tool-call markup, empty output, or an unbalanced code fence are rejected.

## Rollback contract

Compaction is accepted only when the result is smaller than the original and the summary passes validation. Otherwise the exact original message sequence is returned. A caller can retry with smaller chunks when older content exceeds the safe input budget.

## Zero-tool summary contract

A summary is a plain factual block. It never instructs the model to invoke tools, never embeds credentials, and never changes the meaning of identifiers. Clients should retain the original transcript until the compacted result has been validated.
