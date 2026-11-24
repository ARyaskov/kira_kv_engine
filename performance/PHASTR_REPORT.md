# PHastR for exact static u64 dictionaries

On 10 million keys the PHastR dictionary built in 717 ms and returned a value in 38.7 ns per random hit. The existing exact PtrHash25 path took 1,708 ms and 74.8 ns respectively. PHastR saved 1.65 MiB across the entire dictionary.

## Results

Times are arithmetic means of two runs in opposite backend orders. The change column shows the difference relative to PtrHash25. The [raw CSV](phastr_compare.csv) records both observations and all size counters in bytes.

| Keys | Metric | Exact PtrHash25 (lean) | Exact PHastR | Change |
|---:|---|---:|---:|---:|
| 65,536 | Build with payload, ms | 6.61 | 4.68 | −29.1% |
| | MPH, bits/key | 3.348 | 2.120 | −36.7% |
| | Dictionary, MiB | 1.026 | 1.017 | −0.93% |
| | Random hit with value read, ns/query | 13.67 | 6.60 | −51.7% |
| | Absent key, ns/query | 11.34 | 4.55 | −59.9% |
| 10,000,000 | Build with payload, ms | 1,707.88 | 716.86 | −58.0% |
| | MPH, bits/key | 3.330 | 1.943 | −41.7% |
| | Dictionary, MiB | 156.558 | 154.904 | −1.06% |
| | Random hit with value read, ns/query | 74.79 | 38.70 | −48.3% |
| | Absent key, ns/query | 67.02 | 27.33 | −59.2% |

At 10 million keys the hit timings ranged from 68.32 to 81.26 ns for PtrHash25 and from 38.19 to 39.21 ns for PHastR. Miss timings ranged from 62.93 to 71.10 and from 24.15 to 30.52 ns respectively. Two observations establish the direction on this workload with either execution order. They give limited precision for the magnitude.

## How to reproduce

Windows 11 Pro, Intel Core i7-12700, 25 MiB L3, Rust 1.100.0, x86_64-pc-windows-msvc. Both backends use the same release binary, x86-64-v3, fat LTO and one build worker. The benchmark process inherited affinity mask 16 (logical CPU 4). From the project directory in PowerShell 7:

```powershell
$env:CARGO_TARGET_DIR = 'D:/codex-build/kira-kv-phastr/target'
cargo build --release --features phastr --example phastr_compare
$exe = Join-Path $env:CARGO_TARGET_DIR 'release/examples/phastr_compare.exe'
$process = Get-Process -Id $PID
$previous = $process.ProcessorAffinity
try {
    $process.ProcessorAffinity = [IntPtr]16
    & $exe 1000000 65536 10000000
    & $exe --phastr-first 1000000 65536 10000000
} finally {
    $process.ProcessorAffinity = $previous
}
```

The benchmark generates distinct pseudorandom u64 keys, independent u64 payloads, one million uniformly sampled hit queries with replacement and one million distinct miss keys per size. The same streams drive both backends. Each build starts with input slices in memory and ends with a usable dictionary. PtrHash25 uses `build_exact_u64` in lean mode and populates the payload through its public slot lookup. PHastR places both original keys and values in MPH order. Build time includes these steps and any per-build thread-pool setup. Bulk input generation and correctness checks are outside the timers.

Before each timed lookup the example verifies every inserted value and every absent key. All eight backend/size/run combinations had zero errors. Lookup times measure elapsed time per scalar query in a stream, including exact verification and, for hits, the value read. They do not measure isolated request latency or percentiles.

Size is the backend's reported MPH storage plus eight bytes per stored key and eight per value. The figures exclude the outer dictionary handles, allocator overhead, transient build buffers and benchmark input. At 10 million keys each complete dictionary exceeds L3 by more than 6×. Both MPH tables alone fit in L3. The experiment does not isolate cache misses or establish performance when the MPH table alone exceeds L3.

## Relation to the paper

PHastR divides a bucket's seed choices across several layouts. Within each layout, cyclic shifts of occupancy words test many rotations together. Trying another layout can separate keys that collide under every rotation of the first one. Buckets that remain unplaced move to subsequent levels. We use the implementation from `sux` 0.15.4 with its default eight-bit seeds and four layouts. The paper's comparison uses PHast+ with wrapping on AMD EPYC. The measurements above use this engine's PtrHash25 on Intel. [Paper, v4](https://arxiv.org/pdf/2610.17833v4) · [PHastR in sux 0.15.4](https://docs.rs/sux/0.15.4/sux/func/struct.PHastR.html)

The optional `phastr` feature exposes the in-memory point dictionary. The sorted PGM engines serve range and neighbor queries separately.
