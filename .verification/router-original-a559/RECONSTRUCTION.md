# Original a559 input/key reconstruction

The owning runtime's ReceiptJournal supplies the original request and immutable consumer corpus. Its operation directory contains consumer-inputs, receipt, runtime, source and lock. The receipt contains request, consumer input counts, and final execution output; no separate compiler-pair artifact is present there.

`reconstruct-requested-key.py` loads that corpus in the original runtime, parses the captured analysis roots, applies the existing `_project_base_modules` to the request's retained base overlay, and calls `ForkPointKey.of`. It invokes no compiler build, detector, analysis operation or resubmission. Both reconstructed module-source identities match the original JSON report:

- head: 302 modules, `191271d2d695073b66a9f0488af73b0b`
- base: 302 modules, `05b3b27db4410540a20df186e5501dc6`

An earlier conversation summary reversed those two labels; the original JSON and the reconstruction agree as listed above.

`reconstructed-requested-key.json` contains the reconstructed key and all685 supplied, non-overridden file fingerprints used by that key. These are retained compiler inputs, not evidence that mypy actually read every one. The key has base_sources=`f9f17d5673147c5ee68129fe8f46a089` and mypy_options=`61abb91db92c6358d6b43188126fbb44`, fork point e7669986fea34474fd144b91cbce5d8775d6c865, code dfa7ad45306fb9ed.

This is a reconstructed requested key, not a recovered record of the actual warm slot. It does not recover the raw base/head compiler pair or unseen provider reads and does not explain the141 new findings. The original154/13/141 result stands.

Validation output: reconstructed-requested-key-validated.log, PROCESS_EXIT=0.
