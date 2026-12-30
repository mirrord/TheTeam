# Proposed isolated runner for generated-code benchmarks

**Status: design for review, not implemented.** Coding tests are not part of
the `capabilities` suite. No benchmark should execute model output on the
host, in the WebGUI server, or through the coding harness.

## Scope and decision

Start with Python functions taking and returning JSON-compatible values.
The initial metric is **pass@1** against a versioned test split. Exclude
interactive programs, dependency installation, repository changes, custom
user test scripts, external services, and other languages.

For the initial Windows deployment, use a disposable Linux VM under Hyper-V
per candidate. This gives untrusted Python a separate kernel from the host.
It costs more startup time and requires an administrator-provisioned image.
A timeout around a host subprocess or a Python virtual environment is not an
isolation boundary. A shared-kernel container alone is not the proposed
boundary either. If the approved isolation facility is unavailable, refuse
the run; never fall back to a local interpreter.

## Data flow and trust boundaries

1. **Preparation:** A maintainer reviews the dataset license and pins the
   data revision, adapter, test fixtures and guest image digest. Normalize
   cases to an ID, public problem statement, function name and typed input
   schema. Keep reference outputs and test fixtures outside the model prompt.
   Reject tasks requiring executable dataset setup or unsupported values.
2. **Generation:** Reuse the evaluation runner and a tool-free, isolated
   subject. Accept one bounded Python source response per case and round.
   Do not automatically retry a wrong answer or ask the model to repair it.
3. **Dispatch:** A local, separately provisioned broker owns VM lifecycle.
   A non-privileged evaluator submits an opaque case ID and candidate text;
   it cannot choose an image, host path, shell command or guest privileges.
   Initially allow CLI submission only, explicitly enabled by the operator.
4. **Execution:** Boot a clean, verified guest with no virtual NIC, host
   mounts, clipboard, credentials, model access or persistent writable disk.
   Run as an unprivileged user with a read-only runtime and bounded temporary
   storage. Deliver just the candidate and one input at a time over a bounded
   host/guest channel. Use fresh interpreter state for each input. Never
   deliver expected outputs or executable grading logic to the candidate.
5. **Judgment:** Treat guest output as untrusted data. Accept exactly one
   bounded, schema-validated JSON value per input. A trusted comparator
   outside the guest determines correctness, not a guest-reported pass flag.
   Keep hidden fixtures and raw stdout/stderr out of the report and logs.
6. **Cleanup:** The broker owns an independent deadline, destroys the VM
   and discards its writable storage on every exit, including cancellation.
   Reconcile orphaned jobs on startup. Block further work on cleanup failure.

## Proposed limits and results

| Limit | Initial value |
|---|---:|
| Concurrent guests | 1 |
| Guest CPU / memory | 1 vCPU / 1 GiB |
| Temporary storage / process limit | 64 MiB / 32 |
| Source / result size | 64 KiB each |
| Guest boot deadline | 60 s |
| Execution deadline | 5 s per input, 30 s per candidate |

Separate model generation, boot, execution and cleanup timings. Store the
dataset, adapter, runtime image and limit versions in the resume signature.
Report `passed`, `wrong_answer`, `invalid_output`, `runtime_error`,
`timeout`, `resource_limit`, `cancelled` and `infrastructure_error`
separately. Only a completed candidate passing every test scores 100.
Candidate failures score zero. Do not publish a complete pass@1 comparison
for cancelled or infrastructure-incomplete runs; report coverage explicitly.

## Approval and verification gates

Before implementation, confirm the VM boundary, operator provisioning,
resource budget, supported Python version and first licensed dataset.
Before enabling any generated-code run, verify:

- Missing isolation, wrong image or unsupported limits prevent dispatch.
- A known correct fixture passes and a plausible incorrect fixture fails.
  A fabricated success message cannot substitute for returned values.
- Separate candidates cannot observe earlier scratch data, the host
  workspace, host environment, network, or hidden reference answers.
- Time, memory, output and cancellation limits terminate work and leave no
  guest or writable storage behind, including after broker restart.
- Failed cleanup prevents another job; resumed and rebuilt reports retain
  original outcomes without executing code again.
