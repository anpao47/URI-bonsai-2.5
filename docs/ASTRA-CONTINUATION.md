# Astra continuation, through December 2, 2026

## Frozen Neon reference

RC4 source commit `086933edd77aa4d1214d9fb3c499b4e3182abc5a` and tree `e351ae9ce84b343ba10a77047f46e7ee22c38f3b`, based on llama.cpp b12760 `d9dae03443bd8cae19b2ecd75d5da316b0b238e7`. The 15-patch RC4 series and separate RC3 fix-only patch are preserved in the [source handoff](../rc4-handoff/README.md). This is source provenance, not a claim that a fresh binary rebuild is byte-identical. The archived primary profile is 64K per agent with two available slots; single-slot and full-vocabulary fallbacks are documented in the handoff. No claim is made here about the currently active live profile.

## Qualified controls and bounded observations

| Step | Finding | Scope |
| --- | --- | --- |
| Sprint 5 launcher adoption | Three CPU admission entry points qualified. One physical RC4 uncached 32K request returned the exact archived 305-byte answer at EOS and recovered independently. | Control confirmation, not a new performance improvement. |
| Sprint 5 near-64K RC4 | One 61,440-token uncached request returned the 326-byte target exactly, 66 tokens through EOS, in 129.098 s and 5.660 Wh GPU board energy. | One single-slot test; 528 samples showed equal preferred and resident bytes in both regions. |
| F5 sampler repair (CPU) | Both repaired branches retained the required minimum ten tokens, produced the same 248 original IDs in the tested nucleus case and resolved the tested greedy tie identically. | Development-only. The custom ranking/filtering route is refused by the pinned Vulkan backend, so GPU-native sampling remains unqualified. |
| F6-R physical Arm A | Corrected RC4 full-vocabulary diagnostic returned the exact six-token golden response and EOS. Submitted index snapshots recovered the required K/V store evidence. | One fixture, not evidence for every cache cell or speculative cycle. |
| F6-R physical Arm B | Corrected catch-up reached EOS and matched all 32 comparable state/sampling fields, but its linked Vulkan library lacked four mandatory scheduling records. | Strict failure. Both A/B used Vulkan logits and host sampling. Arms C/D did not run. Independent cleanup passed. |

The F6-R Arm B binary matched its registered hash; the hash proved identity but not that the binary was compiled from every final translation unit. An overlapping incremental build reused a stale Vulkan object despite the executable reporting the final commit. A cache-disabled forensic recompile of the same candidate source produced the missing markers. It did not replace the registered library or change the failed verdict. Keep both evidence sets. The F6-R ledger reached entry 104.

## Next qualification gate

Rebuild each F6-R arm from checksum-bound, quiescent source in separate fresh GYLF build directories, with compiler caches off. Verify that the actual linked libraries contain the four receipt-producing paths and confirm the stale artifact fails that verification. Then qualify the fixed hook in a bounded offline Vulkan witness where available. Physical readmission and its own authority are separate; there is no new URI performance claim or release promotion.

The original eight-request dependent plan requires 630 seconds against the 600-second active budget. The six-request alternative fits on paper at 508 seconds and retains rollback, termination, slot reuse and cache restoration checks; neither has run. Do not treat the 508-second estimate as measured qualification.

**Disposition:** retain frozen RC4. RC5, compact-vocabulary physical Arms C/D, native Vulkan sampling, and performance gains for the catch-up path remain unqualified.
