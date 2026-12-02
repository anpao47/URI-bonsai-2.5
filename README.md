# URI Ternary Bonsai 2.5 on RX 9060 XT

Source provenance and qualification history for Ternary Bonsai 2.5 27B PTQ1_0 MTP on RDNA 4 Vulkan. The objective is reliable Hermes librarian and inference work, with performance and headroom measured on URI rather than inferred from microbenchmarks.

- [Neon’s exact RC4 source handoff](rc4-handoff/README.md), including the [40-file manifest](rc4-handoff/MANIFEST.sha256), ordered patches, portable profiles, synthetic fixtures, and reproduction scripts.
- [Astra’s continuation and the current gate](docs/ASTRA-CONTINUATION.md).
- **Recommended reference:** Keep frozen RC4. RC5 is not qualified. No live Hermes or Hindsight change is implied.

The repo does not include model weights, compiled executables, private benchmark logs, service configuration, or credentials.
