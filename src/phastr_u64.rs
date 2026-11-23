use crate::IndexError;
use dsi_progress_logger::no_logs;
use mem_dbg::{MemSize, SizeFlags};
use std::num::NonZeroUsize;
use sux::func::PHastR;

/// In-memory static u64→u64 dictionary backed by the PHastR minimal perfect hash.
///
/// Keys and values are stored in MPH slot order. Each lookup checks the entire
/// original key at the candidate slot before returning its value.
pub struct PhastRU64Index {
    mph: Option<PHastR<u64>>,
    keys_by_slot: Box<[u64]>,
    values_by_slot: Box<[u64]>,
}

impl PhastRU64Index {
    /// Build a static dictionary on one thread.
    ///
    /// The input slices must have the same length. Each value corresponds to the
    /// key at the same input position. Duplicate keys return an error.
    pub fn build(keys: &[u64], values: &[u64]) -> Result<Self, IndexError> {
        Self::build_parallel(keys, values, NonZeroUsize::MIN)
    }

    /// Build a static dictionary with the specified number of construction threads.
    ///
    /// The same input requirements as [Self::build] apply. The thread pool is
    /// local to the build and is released before the dictionary is returned.
    pub fn build_parallel(
        keys: &[u64],
        values: &[u64],
        threads: NonZeroUsize,
    ) -> Result<Self, IndexError> {
        if keys.len() != values.len() {
            return Err(IndexError::InvalidConfig("keys and values must have equal length"));
        }
        Self::build_with_values(keys, Some(values), threads)
    }

    /// Build an exact key-to-slot index without allocating a separate value table.
    ///
    /// On this index, `get` returns the same slot as `lookup_u64`, as a `u64`.
    pub fn build_keys_parallel(keys: &[u64], threads: NonZeroUsize) -> Result<Self, IndexError> {
        Self::build_with_values(keys, None, threads)
    }

    fn build_with_values(
        keys: &[u64],
        values: Option<&[u64]>,
        threads: NonZeroUsize,
    ) -> Result<Self, IndexError> {
        if keys.is_empty() {
            return Ok(Self {
                mph: None,
                keys_by_slot: Box::default(),
                values_by_slot: Box::default(),
            });
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .build()
            .map_err(|err| IndexError::Mph(format!("PHastR thread pool: {err}")))?;
        let mph = pool.install(|| PHastR::<u64>::try_par_new(keys, no_logs![])).map_err(|err| {
            // Sux reports failures through an untyped error and detects duplicates
            // using signatures. Confirm duplicates from the original keys on failure.
            let mut sorted = keys.to_vec();
            sorted.sort_unstable();
            if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                IndexError::DuplicateKey
            } else {
                IndexError::Mph(format!("PHastR: {err}"))
            }
        })?;
        let mut keys_by_slot = vec![0; keys.len()];
        let mut values_by_slot = values.map_or_else(Vec::new, |_| vec![0; keys.len()]);
        for (i, &key) in keys.iter().enumerate() {
            let slot = mph.get(key);
            keys_by_slot[slot] = key;
            if let Some(values) = values {
                values_by_slot[slot] = values[i];
            }
        }
        Ok(Self {
            mph: Some(mph),
            keys_by_slot: keys_by_slot.into_boxed_slice(),
            values_by_slot: values_by_slot.into_boxed_slice(),
        })
    }

    /// Return the slot if the original key equals the query.
    #[inline]
    pub fn lookup_u64(&self, key: u64) -> Option<usize> {
        let slot = self.mph.as_ref()?.get(key);
        (self.keys_by_slot[slot] == key).then_some(slot)
    }

    /// Return the value for the exact key.
    #[inline]
    pub fn get(&self, key: u64) -> Option<u64> {
        self.lookup_u64(key)
            .map(|slot| self.values_by_slot.get(slot).copied().unwrap_or(slot as u64))
    }

    /// Original keys ordered by their MPH slots.
    pub fn keys_by_slot(&self) -> &[u64] {
        &self.keys_by_slot
    }

    /// Number of key-value pairs.
    pub fn len(&self) -> usize {
        self.keys_by_slot.len()
    }

    /// Whether the dictionary contains no entries.
    pub fn is_empty(&self) -> bool {
        self.keys_by_slot.is_empty()
    }

    /// Size of the PHastR function and its owned allocations, excluding keys and values.
    pub fn mph_bytes(&self) -> usize {
        self.mph.as_ref().map_or(0, |mph| mph.mem_size(SizeFlags::CAPACITY))
    }

    /// Size of the MPH function and key and value tables, excluding allocator overhead.
    pub fn memory_usage_bytes(&self) -> usize {
        self.mph_bytes()
            + std::mem::size_of_val(&*self.keys_by_slot)
            + std::mem::size_of_val(&*self.values_by_slot)
    }
}
