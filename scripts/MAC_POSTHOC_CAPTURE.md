# Mac posthoc collection helpers

These helpers collect native frozen-policy trajectories. They never learn,
resume training, modify replay, select a controller by seed, or change source.
Use a fresh Python process. Source/model association stays immutable. Each model
must have a producer-complete ZIP and a matching `.semantics.json`. Open or
partially transferred producer sidecars remain pending.

`mac_posthoc_capture.py` uses `legal_policy_release.inspect_model`, the exact
associated frozen trainer factory, the frozen reward guard, 1000 observations,
two direct normalized actions in `[-1,1]`, and `use_safe_targets=false`. It checks
source, checkpoint SHA, saved counters, semantics, and spaces before prediction.
It uses seed 6001, difficulty .15, `torch.manual_seed(314159 + sample)`,
deterministic inference iff sample zero, and native predict/step until actual
termination. The recorder rate is explicitly 250 Hz. The frozen v4 collector's
factory defaults to 500 Hz. The native reset option changes recording density;
it does not change physics integration or policy frequency. Each file records
that choice. All frozen collector outcome, legality, harm and simulator recorder
metadata are retained. Actor initialization, if present, stays explicit.
Training counters are never replaced with collection steps.

Each NPZ and sidecar includes Mac runtime, sample index, inference-only origin,
source-manifest/checkpoint/sidecar/collector/helper SHA, and no cross-platform
bit-identity claim. Per-file provenance remains authoritative. An exclusive
per-user model-SHA/sample lock prevents concurrent duplicate native rollouts,
even when output directories differ. A partial is saved in a hidden unique
subdirectory, outside the ready directory's `*.npz` glob. Completed files are
linked into place exclusively after full numeric QC. Existing files are never
replaced. Hidden partials stay intact after an interruption.

The manager defaults to queue inspection. Its config lists required checkpoint
stems, source, output root and sample indices. SAC dispatch comes first, one
sample per child, with TWO native collectors total across the Mac user. There
is no per-policy or per-arm concurrency limit: both slots can collect different
SAC samples. Existing collector PIDs consume slots. Active model/sample pairs
are reserved, including all five samples for a frozen collect-only child. Each
new child runs at nice 10 with BLAS/Torch one thread. A per-user lock prevents
duplicate managers. STOP prevents new dispatch, drains active children and
exits. The manager waits for future checkpoints without a loop deadline. It
refuses live operation while the old PPO loop exists, even with
`--old-loop-retired`; it never kills that loop or an active PPO child.

An arm can set `canonical_captures` to the directory containing its existing
canonical NPZ files (normally `<models>/trajectories`). A top-level setting is a
fallback when an arm does not specify one. Valid canonical files satisfy the
sample requirement without making a Mac duplicate. Validation binds actual
bytes, embedded and external provenance, model counters, source, direct-action
semantics, native capture protocol and episode completion. Original paths and
sidecars remain authoritative; origin is never relabeled. Completed file checks
are cached by inode, size, mtime, ctime and checkpoint evidence. Existing
completion receipts remain untouched. New receipts count validated files only.

In live manager operation, an invalid local output can be quarantined only if
its sidecar identifies this Mac inference helper and matches the model/source.
The manager must first establish that the model/sample is inactive. Original
bytes and sidecar move to a unique `.interrupted-*` directory before retry.
Unknown, foreign or still-active artifacts stay in place. Dry runs never
quarantine files. Invalid canonical evidence is preserved and never counted.

The publisher defaults to local QC and prints a dry-run plan. Collection and
scheduling do not publish. A reviewed live invocation requires the existing
login host and node Python with NumPy. Immediately before staging, it queries
actual node `/tmp` filesystem free bytes and the user's hard quota. Available
space is the smaller of filesystem free bytes and the remaining quota under
the allocated 10 GiB cap. Unavailable or insufficient quota evidence declines
staging. An operator-supplied free-byte estimate is not accepted.

Payloads stage under `/tmp/jdr317-streetcraft-mac-supplements-1663157` on the
allocated node through the existing SSH ControlMaster and nested node SSH.
Nested command arguments are quoted at both SSH boundaries. There is no Slurm
rsync stdio or duplicate payload upload to shared NAS. Content-addressed stages
and `rsync --ignore-existing` preserve previous stage bytes and receipts.

Before any pause, the node validates complete NPZ arrays, hashes, source,
checkpoint, counters, reward metadata and sample protocol. It supports only
canonical v4 dry SAC `--collect-only`, found by UID and exact trainer,
checkpoint, output, algorithm, environment and zero-step arguments. Missing,
ambiguous or already-stopped collectors are declined or remain pending. No
learner is eligible. Final in-process training recordings remain unsupported.

Before SIGSTOP, the publisher writes an unfinished lease with publisher PID and
Linux startticks plus collector PID and startticks. An independent detached
watchdog must acknowledge that lease. A per-collector lock serializes publishers.
The publisher rechecks the exact collect-only command and uses a Linux pidfd to
signal the same process across PID reuse. The watchdog has detached stdio and
session state, so publisher SIGKILL or SSH hangup does not terminate it. If the
publisher dies with an unfinished lease, the watchdog revalidates the exact
collector command and startticks, then resumes only that collector through a
pidfd. A lease is marked complete only after successful SIGCONT. If the
collector exited, its unfinished lease remains evidence; another PID is never
resumed. This protects against publisher death, not node/kernel failure or an
independently killed watchdog.

While paused, only process/path metadata checks and exclusive symlink creation
occur. The publisher observes STOP, recomputes the lowest missing/incomplete
sample and publishes only a strictly greater stochastic index. Existing files,
dangling symlinks, open current NPZs and sidecars are never overwritten. Sidecar
then NPZ symlinks use exclusive creation. No network, copy, ZIP parsing or
hashing occurs during the pause. Normal cleanup resumes in `finally`; TERM/HUP
raise through cleanup. SIGKILL recovery belongs to the detached watchdog. A
newly created orphan sidecar remains visible if NPZ symlink creation fails.

Tests retain temporary synthetic fixtures and signal only explicitly spawned
mock collectors. The Linux fixture kills a paused mock publisher with SIGKILL
and SIGHUP and verifies heartbeat recovery plus completed leases. Existing
current-index, no-overwrite, identity-race, exception and normal resume cases
remain covered. Optional actual-evidence tests use the retained genuine private
capture and skip outside its artifact tree. A separate retained same-Mac v4
SAC25k sample-1 diagnostic compares fresh 250/500 Hz full episodes at every
policy boundary. That development case is not a quantitative benchmark or a
cross-platform identity claim. Quantitative evaluation remains on Linux.

No manager or live publisher is started by tests. The parent reviews the patch,
then adopts and launches it under the existing task authorization.
