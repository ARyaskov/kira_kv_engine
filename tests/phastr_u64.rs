#![cfg(feature = "phastr")]

use kira_kv_engine::{IndexError, PhastRU64Index};
use std::num::NonZeroUsize;

#[test]
fn exact_get_uses_the_payload_for_each_key_and_rejects_misses() {
    let keys: Vec<_> = (0..40_000u64)
        .rev()
        .map(|key| key.wrapping_mul(0x9e37_79b9_7f4a_7c14))
        .chain([u64::MAX])
        .collect();
    let values: Vec<_> = (0..keys.len() as u64).map(|value| value.rotate_right(5)).collect();
    for threads in [1, 4] {
        let index =
            PhastRU64Index::build_parallel(&keys, &values, NonZeroUsize::new(threads).unwrap())
                .unwrap();
        let mut seen = vec![false; keys.len()];
        for (&key, &value) in keys.iter().zip(&values) {
            let slot = index.lookup_u64(key).unwrap();
            assert!(!std::mem::replace(&mut seen[slot], true));
            assert_eq!(index.get(key), Some(value));
        }
        assert!(seen.into_iter().all(|occupied| occupied));
        for miss in (0..40_000u64).map(|key| 2 * key + 1) {
            assert_eq!(index.get(miss), None);
        }
        assert_eq!(index.len(), keys.len());
        assert!(!index.is_empty());
        assert!(index.mph_bytes() > 0);
        assert_eq!(index.memory_usage_bytes(), index.mph_bytes() + 16 * keys.len());
    }
}

#[test]
fn key_only_index_returns_slots_without_a_value_table() {
    let index = PhastRU64Index::build_keys_parallel(&[7, 0, u64::MAX], NonZeroUsize::MIN).unwrap();
    for (slot, &key) in index.keys_by_slot().iter().enumerate() {
        assert_eq!(index.lookup_u64(key), Some(slot));
        assert_eq!(index.get(key), Some(slot as u64));
    }
    assert_eq!(index.get(5), None);
    assert_eq!(index.memory_usage_bytes(), index.mph_bytes() + 24);
}

#[test]
fn small_inputs_and_invalid_builds() {
    let empty = PhastRU64Index::build(&[], &[]).unwrap();
    assert_eq!(empty.get(0), None);
    assert!(empty.is_empty());
    assert_eq!(empty.memory_usage_bytes(), 0);

    let singleton = PhastRU64Index::build(&[u64::MAX], &[0]).unwrap();
    assert_eq!(singleton.get(0), None);
    assert_eq!(singleton.get(u64::MAX), Some(0));

    assert!(matches!(PhastRU64Index::build(&[], &[0]), Err(IndexError::InvalidConfig(_))));
    assert!(matches!(
        PhastRU64Index::build(&[0, u64::MAX, 0], &[1, 2, 3]),
        Err(IndexError::DuplicateKey)
    ));
}
