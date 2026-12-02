# F6-R admission hold: missing and expired receipts

The exact admission logic was exercised with disposable CPU-only journal state in the development VM. A pending native claim with no independent cleanup receipt blocked all three entry families. A second synthetic claim with internally consistent cleanup evidence but an expired original release deadline also blocked all three. Neither negative changed its pending record. These are expected safeguards, not benchmark results.

No supported late-release or no-scope retirement command was found in the reviewed gate/adoption code. The development user has no systemd user bus there, so the actual user-scope preflight was not modeled in that VM. URI was not changed or retried.

Before another physical attempt, an independently reviewed recovery procedure must preserve the existing journal and failure record, require contemporaneous independent idle, identity and absence evidence, never declare the old trial successful, and keep the hold if any proof is missing. A separate inert launcher qualification must verify expected restrictions across the real scope boundary before a new claim. Frozen RC4 stays the reference.
