//! Compare exact scalar u64-to-u64 dictionaries on identical data and query streams.
//! `cargo run --release --features phastr --example phastr_compare -- 1000000 65536 10000000`
//!
//! CSV rows follow execution order. Pass `--phastr-first` before the counts to
//! reverse the default PtrHash25-first order at every dataset size.

use kira_kv_engine::{IndexBuilder, PhastRU64Index};
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

// SplitMix64's bijective mixer gives disjoint keys for disjoint ordinal ranges.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn ns_per_query(keys: &[u64], get: &impl Fn(u64) -> Option<u64>) -> f64 {
    let start = Instant::now();
    for &key in keys {
        black_box(get(black_box(key)));
    }
    start.elapsed().as_secs_f64() * 1e9 / keys.len() as f64
}

struct Workload {
    keys: Vec<u64>,
    values: Vec<u64>,
    hits: Vec<u64>,
    misses: Vec<u64>,
}

impl Workload {
    fn new(keys: u64, queries: u64) -> Self {
        Self {
            keys: (0..keys).map(mix).collect(),
            values: (0..keys).map(|i| mix(i ^ 0x114d_a0b6_73f1_a273)).collect(),
            hits: (0..queries).map(|i| mix(mix(i ^ 0x2be5_094d_a35b_7d28) % keys)).collect(),
            misses: (keys..keys + queries).map(mix).collect(),
        }
    }

    fn run_ptrhash(&self) -> Result<(), Box<dyn Error>> {
        let start = Instant::now();
        let index = IndexBuilder::new()
            .with_lean_mph(true)
            .with_parallel_build(false)
            .build_exact_u64(&self.keys)?;
        let mut payload = vec![0; self.keys.len()].into_boxed_slice();
        for (&key, &value) in self.keys.iter().zip(&self.values) {
            payload[index.lookup_u64(key).expect("built key missing")] = value;
        }
        let build_ms = start.elapsed().as_secs_f64() * 1e3;
        self.measure(
            "ptrhash25",
            build_ms,
            index.mph_bytes(),
            index.memory_usage_bytes() + size_of_val(payload.as_ref()),
            |key| index.lookup_u64(key).map(|slot| payload[slot]),
        );
        Ok(())
    }

    fn run_phastr(&self) -> Result<(), Box<dyn Error>> {
        let start = Instant::now();
        let index = PhastRU64Index::build(&self.keys, &self.values)?;
        let build_ms = start.elapsed().as_secs_f64() * 1e3;
        self.measure("phastr", build_ms, index.mph_bytes(), index.memory_usage_bytes(), |key| {
            index.get(key)
        });
        Ok(())
    }

    fn measure(
        &self,
        backend: &str,
        build_ms: f64,
        mph_bytes: usize,
        total_bytes: usize,
        get: impl Fn(u64) -> Option<u64>,
    ) {
        let wrong_hits = self
            .keys
            .iter()
            .zip(&self.values)
            .filter(|&(&key, &value)| get(key) != Some(value))
            .count();
        let wrong_misses = self.misses.iter().filter(|&&key| get(key).is_some()).count();
        assert_eq!((wrong_hits, wrong_misses), (0, 0), "{backend} failed the exact oracle");

        let hit_ns = ns_per_query(&self.hits, &get);
        let miss_ns = ns_per_query(&self.misses, &get);
        println!(
            "{backend},{},{},{build_ms:.6},{mph_bytes},{total_bytes},{hit_ns:.6},{miss_ns:.6},{wrong_hits},{wrong_misses}",
            self.keys.len(),
            self.hits.len(),
        );
    }
}

fn count(text: &str) -> Result<u64, String> {
    match text.parse::<u32>() {
        Ok(value) if value > 0 && value < u32::MAX => Ok(u64::from(value)),
        _ => Err(format!("expected a count in 1..{}, got {text:?}", u32::MAX)),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1).peekable();
    let phastr_first = args.next_if(|arg| arg == "--phastr-first").is_some();
    let query_count = args.next().as_deref().map_or(Ok(1_000_000), count)?;
    let mut sizes = args.map(|arg| count(&arg)).collect::<Result<Vec<_>, _>>()?;
    if sizes.is_empty() {
        sizes.extend([65_536, 10_000_000]);
    }

    println!(
        "backend,keys,queries_per_scenario,build_ms,mph_bytes,total_index_bytes,hit_ns,miss_ns,wrong_hits,wrong_misses"
    );
    for key_count in sizes {
        let workload = Workload::new(key_count, query_count);
        if phastr_first {
            workload.run_phastr()?;
            workload.run_ptrhash()?;
        } else {
            workload.run_ptrhash()?;
            workload.run_phastr()?;
        }
    }
    Ok(())
}
