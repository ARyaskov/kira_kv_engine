# Kira KV Engine

![Crates.io Downloads (recent)](https://img.shields.io/crates/dr/kira_kv_engine)

`kira_kv_engine` is a high-performance key→id index toolkit for Rust.
**Six engines** under one roof, each tuned for a specific workload shape — static
MPH (lean & default), dynamic LSM-on-MPH, hybrid byte-key, learned PGM (u64 and
u128). Edition 2024, Rust 1.96+.

| Engine | Memory | Lookup | Insert/Delete | Range | Best for |
|---|---:|---:|:---:|:---:|---|
| **Index (lean)** | **0.42 B/key** | **13 ns** | ❌ static | ❌ | Closed-world point lookups (top pick) |
| **Index** (default) | 3.8 B/key | 23 ns miss / 56 ns hit | ❌ static | ❌ | Open-world point lookups (Bloom-rejected misses) |
| **DynamicIndex** | keys + ~30 B/key | 39 ns | ✅ ~540 ns | ❌ | Mutable byte-key sets (LSM on top of MPH) |
| **HybridIndex** | 4.4–6.8 B/key | 60–118 ns | ❌ static | hash-space | Universal byte keys + batch queries |
| **PgmIndex** | 8 B/key | 138 ns | ❌ static | ✅ semantic | u64 range queries (timestamps, IDs) |
| **PgmIndexU128** | 16 B/key | 144 ns | ❌ static | ✅ semantic | UUID/SHA range queries |

10M random keys, single thread, Apple M-series (aarch64); memory is the whole
index, lookups are random hits (`cargo bench --bench engines` prints this table
for your machine). The static MPH is **minimal**: ids are exactly `[0, n)`.

---

## Choosing an index

> **The flowchart**: do you need **range queries**? If yes → PgmIndex (u64) or HybridIndex (bytes).
> Otherwise → Index (use `lean_mph` if your queries are always valid keys).

### Decision table

PtrHash25 backs the default static `Index`. For an immutable `u64` → `u64`
dictionary with exact single-key lookups, enable the optional `phastr` feature
and build `PhastRU64Index` from matching key and value slices.
`get` checks the complete key and returns the value stored at its MPH slot.
See the [local comparison with exact PtrHash25](performance/PHASTR_REPORT.md)
for build time, retained size and end-to-end hit and miss timings.

| Question | Yes | No |
|---|---|---|
| All queries from the build set? (closed world: dictionary, vocab, deduped IDs) | **Index (lean)** | Index |
| **Need frequent insert/delete?** | **DynamicIndex** (LSM-tree on MPH tiers) | use a static engine |
| Need `range(min, max)` over byte keys? | HybridIndex (hash-space) | … |
| Need `range(min, max)` over **u64** with proper ordering? | **PgmIndex** | … |
| 16-byte keys (UUID, SHA-128, IPv6) + range? | **PgmIndexU128** | use Index |

### Use-case recipes

**Bioinformatics: VCF indexer (600M variants, 20K genes, range queries)**

```rust
use kira_kv_engine::{IndexBuilder, PgmBuilder};

// 600M rsIDs → file offset (closed set after build → lean)
let rs_index = IndexBuilder::new()
    .with_lean_mph(true)               // 0.42 B/key, ~13 ns warm
    .build_index(rs_keys)?;

// Variant positions (chrom<<56 | pos) → file offset, with range queries
let pos_index = PgmBuilder::new()
    .with_epsilon(64)
    .with_bloom_filter(true)
    .build(packed_positions)?;

// 20K gene names → coordinate region (lean, ~8 KB total)
let gene_index = IndexBuilder::new()
    .with_lean_mph(true)
    .build_index(gene_names)?;

// "All variants in chr1:1M-2M" — semantic range over u64 keys, O(1) space.
let variants_in_region: std::ops::Range<usize> = pos_index.range(start, end);
```

**LLM token vocabulary (closed set, ~100K tokens)**

```rust
let token_index = IndexBuilder::new()
    .with_lean_mph(true)        // tokens fixed at training time
    .build_index(tokens)?;       // ~40 KB, ~13 ns lookup
```

**URL shortener (open world — invalid lookups happen)**

```rust
let url_index = IndexBuilder::new()
    // lean_mph=false (default) — rejects most foreign IDs, probabilistically
    .build_index(short_codes)?;  // 3.8 B/key, misses rejected by the Bloom filter
```

**Real-time analytics with skewed access (Zipfian)**

```rust
use kira_kv_engine::{DynamicHotTier, HotTierIndex};
use std::sync::Arc;

// Shared by every query thread; lookups take a read lock, the frequency
// tracker is only try-locked (contended observations are dropped, not queued).
let tier = Arc::new(DynamicHotTier::new(None, 2048 /* tracker slots */, 1_000_000 /* observations per rebuild */));

// On the query path:
if let Some(pos) = tier.lookup_u64(key) { /* hot hit */ } else { /* static index */ }

// On a background thread, whenever tier.should_rebuild():
let top: Vec<(u64, u64)> = tier.take_top_k(1024);
let keys: Vec<u64> = top.iter().map(|&(k, _)| k).collect();
let positions: Vec<u32> = keys.iter().map(|k| position_in_static_index(*k)).collect();
if let Some(hot) = HotTierIndex::build_from_u64(&keys, &positions, seed) {
    tier.install(hot);          // readers in flight keep the old tier until they finish
}
```

**Mutable keyset with insert/delete (online dictionary, session table, etc.)**

```rust
use kira_kv_engine::{DynamicIndex, DynamicConfig};

let mut idx = DynamicIndex::with_config(DynamicConfig {
    flush_threshold: 64 * 1024,    // batch ~64K inserts before tier-flush
    max_tiers: 8,                  // bound tiers; apply writer backpressure
    lean_tiers: false,
    parallel_build: true,
});

let id_alice = idx.insert(b"alice".to_vec());    // stable u32 id, ~540 ns
let id_bob   = idx.insert(b"bob".to_vec());

assert_eq!(idx.lookup(b"alice"), Some(id_alice));
idx.delete(b"alice");
assert_eq!(idx.lookup(b"alice"), None);

// Explicit compact merges all tiers + buffer into one → restores
// single-tier lookup latency (~40 ns). Returns Err and changes nothing if the
// rebuild fails.
idx.compact()?;
```

Stable IDs **never** change across flush/compact — safe to store as external
pointers (e.g. file offsets, row indexes). Every tier hit is verified against the
stored key bytes, so a tier can never answer with another key's id.

**General byte/string keys with range queries**

```rust
use kira_kv_engine::HybridBuilder;

let hybrid = HybridBuilder::new()
    .with_pgm_epsilon(2048)
    .with_lean(true)            // 4.4 B/key
    .build_from_u64(&u64_keys)?; // SIMD-accelerated build path
let positions = hybrid.lookup_batch_u64_simd(&query_keys);
```

---

## Install

```toml
[dependencies]
kira_kv_engine = "0.13"
```

The on-disk formats and parts of the API changed in 0.7 (see *Notes*); pin the
minor version.

## Quick Start

```rust
use kira_kv_engine::IndexBuilder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let keys = vec![
        b"user:1".to_vec(),
        b"user:2".to_vec(),
        b"user:3".to_vec(),
    ];

    // Default — Bloom + fingerprints, probabilistic membership.
    let index = IndexBuilder::new().build_index(keys)?;

    let id = index.lookup_str("user:1")?;
    assert_eq!(id, index.lookup(b"user:1")?);
    Ok(())
}
```

## API overview

All static engines are built once from a unique key set. `Index` returns a
`usize` id in `[0..len())`; the other engines return `u32`/`usize` positions in
the same range.

### `IndexBuilder` (PtrHash25 — point lookups, any key type)

```rust
IndexBuilder::new()
    .with_lean_mph(true)               // ★ -89% memory (closed-world only)
    .with_parallel_build(true)
    .build_index_ref(&keys)?           // borrows: no clone, no 10M frees in the build
    // or .build_index(keys)?          // owned: same build + parallel drop of `keys`
```

Keys are hashed in place in parallel (no arena copy), split into ~32K-key **parts**,
and every part is built independently on its own core with an L2-resident working
set: λ = 3 keys per bucket, cuckoo-style eviction in the pilot search, and a small
per-part remap so the output is a bijection onto `[0, n)`. Duplicate keys are
detected exactly and reported as `IndexError::DuplicateKey`. Key types need
`AsRef<[u8]> + Sync` (`+ Send` for the owned variant) — true for `Vec<u8>`,
`String`, `&[u8]`, `&str`, arrays.

Lookups: `index.lookup(&[u8])`, `lookup_u64(u64)`, `lookup_batch_pipelined(&[&[u8]])`,
`lookup_batch_u64_simd(&[u64])`. The caller-owned variants
`lookup_batch_pipelined_into` and `lookup_batch_u64_simd_into` avoid result
allocation.

`contains()` is the Bloom-filter answer (definite "no", probabilistic "yes"); in
lean mode there is no filter and it always returns `true` — check
`supports_negative_lookups()`.

`membership_mode()` explicitly reports `ClosedWorld`, `Probabilistic` or
`Exact`. `may_contain()` applies the same full membership checks as `lookup`;
`lookup_verified(key, |slot, requested| stored_keys[slot] == requested)` adds
an exact comparison against caller-owned full keys. Newly built hot tiers retain
and compare their original u64 keys; legacy fingerprint-only hot tiers remain
readable and are bypassed by the dynamic cache's exact-hit path.

### `HybridBuilder` (PGM + per-segment mini-MPH)

```rust
use kira_kv_engine::HybridBuilder;

HybridBuilder::new()
    .with_pgm_epsilon(2048)
    .with_lean(true)
    .with_linear_threshold(64)
    .build_from_u64(&u64_keys)?        // SIMD-fast path for u64
    // or .build(&[byte_slices])?
```

Lookups: `hybrid.lookup(&[u8])`, `lookup_u64(u64)`, `lookup_batch_u64_simd(&[u64])`,
`lookup_batch_hashes(&[u64])`.

### `PgmBuilder` (sorted u64 with semantic range queries)

```rust
use kira_kv_engine::PgmBuilder;

PgmBuilder::new()
    .with_epsilon(64)                  // fitting tolerance; measured error <= epsilon + 1
    .with_bloom_filter(true)           // negative-fast
    .with_elias_fano(true)             // compact keys when it saves memory
    .with_target_lookup_ns(50)         // auto-tune ε
    .build(u64_keys)?                  // sorted here; duplicates are an error
```

Lookups: `pgm.index(u64)`, `range(min, max) -> Range<usize>`, `lower_bound`,
`upper_bound`. Segmentation is linear-time (10M keys in ~40 ms single-threaded).

### `PgmIndexU128` (16-byte keys: UUID/SHA-128/IPv6)

```rust
use kira_kv_engine::PgmIndexU128;

let idx = PgmIndexU128::build_from_bytes16(&uuids_be, 64)?;
let pos = idx.index_bytes16(&query_uuid)?;
let range: std::ops::Range<usize> = idx.range(uuid_a, uuid_b);
```

## Serialization

Each of the six engines has a self-contained byte form with a magic, a format
version and a 64-bit checksum; loading verifies the checksum and every structural invariant, so
a corrupt or hostile file is rejected instead of being read out of bounds.
Files are portable between x86_64, aarch64 and other targets.

New builds use length-delimited hashing for short byte keys. Previously written
Index, mmap and Hybrid files keep their original hash and lookup positions when
loaded or saved again. Standalone PGM now uses a checksummed envelope; legacy raw
PGM versions 2, 3 and 4 remain readable. New u64 PGM models use relative f64
slopes (raw v6), keeping dense keys precise even near `u64::MAX`; loaded legacy
models retain their absolute representation on resave. Elias-Fano keeps its
ordinary wire layout while rebuilding a bounded select directory on load.
See [the PGM/Elias-Fano comparison](performance/PGM_EF_REPORT.md) for measured
speed and memory tradeoffs.

Aligned `save_mmap` streams borrowed tables with an incremental checksum, using
fixed buffers instead of table-sized copies and a second file read. Its bytes
and legacy readers stay compatible. Hybrid derives a bounded radix directory
for larger segment sets; the directory narrows routing and is rebuilt on load,
so the serialized format stays unchanged. Hot-tier extraction swaps trackers
briefly under the mutex and selects top-k outside it, with temporary extra
tracker memory. See [the storage/hot-tier/Hybrid comparison](performance/STORAGE_HOT_HYBRID_REPORT.md)
for speed, memory and accuracy evidence.

```rust
// Index: streaming save/load, or in-memory bytes
index.save("keys.idx")?;                       // streams, ~0.5 B/key transient
let restored = kira_kv_engine::Index::load("keys.idx")?;
let bytes = index.to_bytes()?;
let restored = kira_kv_engine::Index::from_bytes(&bytes)?;

// The other engines
let bytes = pgm.to_bytes()?;      let pgm = kira_kv_engine::PgmIndex::from_bytes(&bytes)?;
let bytes = hybrid.to_bytes();    let hybrid = kira_kv_engine::HybridIndex::from_bytes(&bytes)?;
let bytes = u128_idx.to_bytes();  let u128_idx = kira_kv_engine::PgmIndexU128::from_bytes(&bytes)?;
let bytes = dynamic.to_bytes();   let dynamic = kira_kv_engine::DynamicIndex::from_bytes(&bytes)?;
```

`Index::save_mmap` writes aligned, checksummed sections. On Windows,
`Index::open_mmap` references pilots, remap, Bloom and fingerprints in place and
retains a handle that denies write/delete sharing. On Unix the safe opener uses
an owned byte buffer; `unsafe Index::open_mmap_unchecked` provides OS mapping when
the application guarantees the backing file remains immutable. Metadata is small
and owned. Big-endian or unaligned tables are decoded into owned arrays. Legacy
payload containers remain readable. `index.is_memory_mapped()` reports OS backing.

Bloom and fingerprints are independently configurable:

```rust
use kira_kv_engine::{FingerprintBits, IndexBuilder};
let index = IndexBuilder::new()
    .with_bloom_filter(false)                  // hit-heavy workloads
    .with_fingerprint_bits(FingerprintBits::Bits24)
    .build_index_ref(&keys)?;
```

Defaults remain Bloom + fp16. fp16/fp24/fp32 consume 2/3/4 bytes per slot; removing
Bloom saves about 1.38 B/key at large scale. Without Bloom, misses cost a full
MPH/fingerprint probe. Membership remains probabilistic. Lean mode disables both.
Tiny Bloom filters now use complete 64-byte blocks instead of a 16 KiB minimum;
large-filter geometry is unchanged. Existing files retain their original filter
bytes on load/resave; fresh tiny builds can have smaller serialized output.

`MphExternalBuilder` is an additive low-level option for one-pass `u64` input
with a scratch directory and an auxiliary-memory budget. The budget excludes
caller-owned input and final resident index tables. Oversized/skewed partitions
return a typed error before their key arrays are loaded. Its opaque `MphIndex`
uses the existing structurally validated raw PtrHash25 payload without an outer
checksum; byte-key callers must supply their own canonical hashes. See
[`API.md`](API.md) for signatures and membership guarantees.

`DynamicIndex` stores tier keys in byte arenas with metadata directly in MPH-slot
order. Its default full-compaction policy is preserved. Write-heavy workloads can
opt into capped background compaction with `idx.set_background_compaction(true)?`:
four similarly sized tiers merge on one worker while old tiers remain readable.
Publication occurs at flush boundaries. Use `finish_background_compaction` to
include outstanding maintenance in measurements and `compact()` for single-tier
reads. `set_background_compaction(false)` keeps size-tiered merges synchronous;
`set_compaction_ratio` also opts into size tiering. Deserialization restores the
default full-compaction policy. Multiple tiers can increase lookup latency.

`idx.set_compaction_policy(CompactionPolicy::Geometric)?` explicitly selects
logarithmic geometric rebuilding with an adaptive tier budget. Existing modes
retain the hard `max_tiers` cap. Deletion-heavy indexes automatically reclaim
dead keys and tombstone capacity at maintenance boundaries. `try_insert` reports
ID exhaustion and whether an inserted ID was committed before maintenance
failed; after failure, new writes stop until an explicit successful retry.
See [the compaction comparison](performance/COMPACTION_REPORT.md) for measured
write speed, lookup cost and resident/peak allocated memory.


The stage-by-stage 10M-key verification and measured before/after results are in
[performance/REPORT.md](performance/REPORT.md).


## Benchmarks

```bash
cargo bench --bench engines                       # every engine, 10M keys → Markdown table
KIRA_BENCH_N=100000000 cargo bench --bench engines
cargo run --release --example million_build       # Index build/lookup, multi-threaded lookups
# KIRA_BENCH_N / KIRA_BENCH_OPS / KIRA_BENCH_RUNS → key count, lookups, repetitions;
# KIRA_BUILD_TRACE=1 prints build phases.
```

### Current static Index: `million_build`, 40M mixed keys

The paired Windows x86-64 run compares `824e0d1` with the current changes using
40M keys, 10M queries per workload, 20 lookup workers and one pass per state.
All six default-mode lookup rows took 6.3% to 19.4% less time. These are aggregate
ns/query across workers, with unchanged reported index size:

| Metric | Before | After |
|---|---:|---:|
| Default build, ms | 897.93 | 817.01 |
| Lean build, ms | 757.49 | 743.06 |
| Default index, B/key | 3.79 | 3.79 |
| Lean index, B/key | 0.42 | 0.42 |

The first three lean baseline timings were outliers; their apparent fourfold
gain is not a reliable speedup estimate. Separate 1M-key single-thread phase
diagnostics include default-pipeline regressions of 0.65% and 2.2%, so these
results do not establish an improvement for every workload. The complete twelve
rows, process-memory comparison, correctness checks and measurement limits are
in [the static Index report](performance/STATIC_INDEX_REPORT.md).

### 10M random keys, Apple M-series, single thread (`cargo bench --bench engines`)

| Engine | Build s | B/key | Lookup ns | Batch ns | Miss ns |
|---|---:|---:|---:|---:|---:|
| Index (default) | 0.17 | 3.79 | 55.7 | 58.3 | 22.7 |
| Index (lean) | 0.14 | 0.42 | 12.7 | 11.9 | — |
| HybridIndex | 0.64 | 6.80 | 118.2 | 110.5 | 31.7 |
| HybridIndex (lean) | 0.43 | 4.42 | 59.6 | 58.0 | — |
| PgmIndex ε=64 | 0.03 | 8.00 | 138.2 | — | 113.2 |
| PgmIndexU128 ε=64 (2M keys) | 0.02 | 16.00 | 143.7 | — | — |
| DynamicIndex (1M keys, insert 536 ns) | 0.82 | 51.5 | 38.8 | — | — |

Build = `build_index_ref(&keys)` on the library's build pool. The default `Index`
touches three random cache lines per hit (Bloom block, pilot byte, fingerprint); at
10M keys that working set (~38 MB) no longer fits in cache on this machine, which
is the gap between the hit and miss columns. The lean index is 4 MB and stays
cache-resident.

Pilot storage is ~2.7 bits/key (λ = 3, flat bytes, no rank/select on the lookup
path) plus ~0.1 B/key of remap table, against ~2.4 bits/key for the PtrHash paper.

### 0.6.3 → 0.7, same harness, same machine, same data

Both versions measured with `benches/engines.rs` on the same Apple M-series core,
10M random keys and 2M random queries (PGM rows at 200K keys because the 0.6.3
builder is quadratic in segment length; PgmIndexU128 at 2M).

**`Index` (PtrHash25), 10M keys**

| Metric | 0.6.3 | 0.7 | Change |
|---|---:|---:|---:|
| lean: memory, B/key | 0.59 | 0.42 | −29% |
| lean: lookup, ns | 30.5 | 13.3 | 2.3× faster |
| lean: batch lookup, ns | 27.2 | 12.1 | 2.2× faster |
| default: memory, B/key | 4.16 | 3.79 | −9% |
| default: lookup, ns | 79.0 | 62.3 | −21% |
| default: batch lookup, ns | 82.0 | 64.1 | −22% |
| default: miss, ns | 25.1 | 24.9 | = |
| build, s (lean / default) | 0.17 / 0.19 | 0.15 / 0.20 | = |
| id range | `[0, 1.1·n)` | `[0, n)` | minimal |
| `to_bytes` / `from_bytes`, ms | 66 / 54 | 11 / 12 | 6× / 4.5× faster |
| serialized size, MB | 55 | 36 | −35% |

**`HybridIndex`, 10M keys**

| Metric | 0.6.3 | 0.7 | Change |
|---|---:|---:|---:|
| build, s | 117 | 0.50 | 230× faster |
| memory, B/key | 15.5 | 6.8 | −56% |
| lookup, ns | 145 | 111 | −24% |
| lean: build, s | 96 | 0.39 | 245× faster |
| lean: memory, B/key | 13.0 | 4.4 | −66% |
| lean: lookup, ns | 82 | 64 | −22% |

**`PgmIndex` (u64), ε=64**

| Metric | 0.6.3 | 0.7 | Change |
|---|---:|---:|---:|
| build 200K keys, s | 3.04 | <0.01 | >300× faster |
| build 10M keys, s | hours (O(L²)) | 0.02 | — |
| lookup 200K keys, ns | 43.6 | 24.9 | −43% |
| correctness | ~0.1% of built keys not found, 33% on near-linear keys | every key found | fixed |

**`PgmIndexU128`, 2M random 128-bit keys, ε=64**

| Metric | 0.6.3 | 0.7 | Change |
|---|---:|---:|---:|
| build, s | 29.9 | 0.02 | 1500× faster |
| lookup, ns | 237 | 150 | −37% |
| memory, B/key | 16.0 | 16.0 | = (the keys) |

**`DynamicIndex`, 1M keys**

| Metric | 0.6.3 | 0.7 | Change |
|---|---:|---:|---:|
| insert, ns | 362 | 275 | −24% |
| lookup, ns | 29 | 41 | +40% (slower) |
| memory, B/key | 49.9 | 51.5 | +3% |

The DynamicIndex lookup got slower on purpose: every tier hit is now verified
against the stored key bytes. Before, a fingerprint false positive (1/65536 per
foreign lookup) — or, with `lean_tiers`, any foreign key — returned another
key's id.

Not in the table but visible to dependents: in 0.6.3 the AVX2 Bloom check and the
gather-based batch lookup were compiled only when *this* crate was built with
`-C target-cpu` (its `.cargo/config.toml`), so a dependent built with default
flags ran the scalar paths. 0.7 dispatches at runtime and adds prefetch on
aarch64. Run-to-run spread on memory-bound rows is about ±10% on this machine.

## Performance tuning checklist

1. **Closed key set?** Enable `lean_mph(true)` → about 89% less index memory at
   large scale; lookup speed depends on the working set and hardware.
2. **Hugepages on Linux/Windows?** -10–20 ns per lookup at 100M scale. See
   [Hugepages section](#hugepages-windows-linux) below.
3. **Read-heavy after build?** `Index::save` / `Index::load`: a 10M-key index
   serializes in ~10 ms and loads (checksum + validation included) in ~12 ms.
4. **Batched lookups?** Use `lookup_batch_u64_simd_into` (Index) or
   `lookup_batch_u64_simd` (Hybrid) — prefetch pipelines on both x86_64 and
   aarch64, SIMD hashing dispatched at runtime (no `-C target-cpu` needed).
5. **u64 keys to Hybrid?** Use `build_from_u64()` instead of `build()` — SIMD
   hash path.
6. **Building from keys you keep around?** Use `build_index_ref(&keys)` — the
   owned `build_index(keys)` costs an extra clone on your side plus millions of
   frees inside the build.
7. **Build looks slow?** `KIRA_BUILD_TRACE=1` prints per-phase timings. The build
   pool uses every core (`available_parallelism`), or the P-cores on hybrid CPUs
   where the workers are pinned; `KIRA_BUILD_THREADS`, `KIRA_BUILD_CORE_IDS` and
   `KIRA_BUILD_PIN=0` override that.

Use `with_parallel_build(false)` to keep the entire Index build, including
owned-key destruction, on the caller thread. PGM and Hybrid provide
`with_parallel(false)` with the same guarantee. The public `MphConfig` alias
exposes the existing MPH configuration; invalid options return typed
`IndexError::InvalidConfig` or `IndexError::CapacityExceeded` errors.

## Hugepages (Windows / Linux)

Tables ≥ 1 MB are placed in 2 MB hugepages when the process can allocate them;
`kira_kv_engine::hugepages_available()` tells you whether that is the case
(nothing is printed either way).

On Linux reserve pages first, e.g. `sudo sysctl vm.nr_hugepages=1024`.

On Windows you need explicit privilege:
1. `Win+R` → `secpol.msc`
2. *Local Policies* → *User Rights Assignment* → *Lock pages in memory*
3. Add your user (or `BUILTIN\Administrators`)
4. **Log out and log back in** — only new sessions inherit the privilege

## Notes

- Input keys must be **unique**. `Index` detects duplicates exactly (equal keys can
  never be separated by any pilot) and returns `IndexError::DuplicateKey`;
  `PgmBuilder` / `PgmIndexU128` sort their input and return `DuplicateKeys`.
- Static indexes are immutable — modifications require a rebuild.
- **Hashing is platform-independent.** Byte keys use an AES-round hash with
  bit-identical AES-NI, ARMv8-crypto and software backends; 8-byte keys use a
  64-bit mixer. 0.6 fell back to a different hash on hosts without AES-NI, so its
  files with byte keys are only readable on x86_64 with AES.
- Empty inputs are accepted by every engine and build always-miss indexes.
- `IndexConfig` still carries the option fields of the removed in-`Index` PGM
  engine; they are deprecated no-ops and go away in the next breaking release.
- Legacy Cargo features (`serde`, `simd`, `pgm`, `avx512`, …) are accepted and do
  nothing; SIMD paths are dispatched at runtime.
- Public API reference: `API.md`.

## License

MIT
