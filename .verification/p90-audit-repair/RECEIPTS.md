# Distinct original receipts — do not substitute

- `original-terminal-summary.json` is the historical **8aa8c54b54f541bda1f3fad15575c748** derived summary. That run reaped/native1 with empty stdout, 37 streamed type diagnostics and a structural abort. Its bytes are preserved, not rewritten into a newer receipt.
- `original-terminal.json` is the original **08e1dcf16ac74ac4bb02c7d75e4e11bc** terminal/reap record, execution `9d248932-b9a2-4485-a4a3-5e3b7edd50ca`: complete/ReapedRun/reapedtrue/native0. It contains actual NEW108/GONE3 stdout. `original-recovery.log` is that operation's output observer, and `08e1-disposition.json` indexes its findings.
- Exit0 is not NEW0. Four new type-error findings represent seven mypy diagnostics. Forge's fixture-contract review (56866-87823f9ae260) independently executed the exact retained/released fixtures and dispositions six diagnostics at three sites as expected input-language diagnostics, not false mypy results or product errors. Keep all six/three findings visible. This grants no CURRENT or generated-runtime acceptance.
- The remaining driver tuple diagnostic was a real error. Its job input schema was annotated only after 08e1 terminal/reap verification; focused driver mypy exits0. That later source change is not qualified by 08e1.

## Product follow-up, not a green verdict

Two bounded owner repairs are now implemented for separate qualification: native normalization consumes the existing `implicit_instance_members` owner (sorted to retain its old two-key insertion order), and class-argument identity is dispatched to the compared capture family with an unproved default. The latter preserves original left-then-right admission for class pairs and skips admission for other families. Seven other product findings still require repair or reasoned independent disposition. None of the 99 verification/archive findings has been excluded or erased.
