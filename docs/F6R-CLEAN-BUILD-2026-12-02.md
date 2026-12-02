# F6-R clean-build qualification

Both sealed diagnostic branches compiled from detached, clean source into fresh, separate build directories on GYLF. Compiler caching was disabled. The compared effective GGML/llama/Vulkan settings differed from the archived recipe only in compiler-cache selection and cache detection. The normalized compiler command for the pertinent Vulkan translation unit matched its archived recipe and matched across both fresh arms. Both source copies had SHA-256 `f1fe08ec2178629814be2d656861ea187d902b2b58ed41dddf161c242adc1e85` before and after building.

| Arm | Exact source commit | Linked Vulkan library SHA-256 | Scheduling suffix and write-mask guard |
| --- | --- | --- | --- |
| Corrected RC4 | `412e91e54ff9e4d972b14b6f69c51dc86f27afeb` | `f048e328ca0b694da5d698c9bd30fd00657f9c3f89fb6b72a1dd2de822d38f36` | Present in object and ELF |
| Catch-up | `e71821582195a35369176ccce7f5c5055b5f1fda` | `1b20361d30faaa98546b356aa64bde418a8fe1cb1437c1d53ed18a228e6f8633` | Present in object and ELF |

The GGML shared library declares the Vulkan library as an ELF dependency. The archived stale catch-up ELF still failed the same marker check while the archived RC4 ELF passed. Both new libraries and servers passed their fresh SHA-256 manifests.

The previously qualified 976-token synthetic CPU replay ran four parent/observer comparisons (two arms × full/compact vocabulary). All four matched tokens, content, finish and backend flag, ended at EOS, and had clean exit and socket cleanup. This exercises CPU behavior only. No software Vulkan ICD was found in the VM's checked locations. No Vulkan execution is claimed from strings, linkage, or CPU results.

**Disposition:** The binary provenance defect is addressed in the fresh builds. Original Arm B strict failure remains recorded. URI did not run this build and no live service changed. The smallest useful next physical check is the same bounded full-vocabulary A/B receipt pair, after separate readmission under the existing guards. Keep C/D and all longer-dependent runs held until that pair qualifies.
