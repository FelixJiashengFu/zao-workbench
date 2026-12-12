//! Browser-local Tanimoto and deterministic MaxMin. Each Studio instance has
//! its own bounded scratch space. The input bits come from RDKit, not a SMILES parser.
use std::cell::RefCell;

const LIMIT: usize = 200;
type Fingerprint = [u64; 32];

fn score(a: &Fingerprint, b: &Fingerprint) -> f64 {
    let mut shared = 0;
    let mut union = 0;
    for (&x, &y) in a.iter().zip(b) {
        shared += (x & y).count_ones();
        union += (x | y).count_ones();
    }
    if union == 0 {
        1.
    } else {
        f64::from(shared) / f64::from(union)
    }
}

#[derive(Default)]
struct Pool {
    fps: Vec<Fingerprint>,
    order: Vec<usize>,
}

impl Pool {
    // Each candidate keeps its highest similarity to the chosen set. Minimise
    // that maximum, resolving ties by original order. O(nk) time and O(n) space.
    fn pick(&mut self, first: usize, count: usize) -> usize {
        self.order.clear();
        if first >= self.fps.len() || count == 0 {
            return 0;
        }
        let mut nearest = vec![0.0_f64; self.fps.len()];
        let mut next = first;
        for _ in 0..count.min(self.fps.len()) {
            self.order.push(next);
            let mut best = 1.;
            let mut candidate = None;
            for (i, fp) in self.fps.iter().enumerate() {
                nearest[i] = nearest[i].max(score(fp, &self.fps[next]));
                if nearest[i] < best {
                    best = nearest[i];
                    candidate = Some(i);
                }
            }
            // Identical bit sets add no fingerprint diversity.
            let Some(i) = candidate else {
                break;
            };
            next = i;
        }
        self.order.len()
    }
}

thread_local! { static POOL: RefCell<Pool> = RefCell::default(); }

#[unsafe(no_mangle)]
pub extern "C" fn reset(n: usize) -> bool {
    POOL.with_borrow_mut(|pool| {
        *pool = Pool::default();
        if n > LIMIT {
            return false;
        }
        pool.fps.resize(n, [0; 32]);
        true
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mark(row: usize, bit: usize) -> bool {
    POOL.with_borrow_mut(|pool| {
        let Some(word) = pool.fps.get_mut(row).and_then(|fp| fp.get_mut(bit / 64)) else {
            return false;
        };
        *word |= 1 << (bit % 64);
        true
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn similarity(i: usize, j: usize) -> f64 {
    POOL.with_borrow(|pool| match (pool.fps.get(i), pool.fps.get(j)) {
        (Some(a), Some(b)) => score(a, b),
        _ => f64::NAN,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pick(first: usize, count: usize) -> usize {
    POOL.with_borrow_mut(|pool| pool.pick(first, count))
}

#[unsafe(no_mangle)]
pub extern "C" fn selected(i: usize) -> usize {
    POOL.with_borrow(|pool| pool.order.get(i).copied().unwrap_or(LIMIT))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundaries_and_empty_sets() {
        assert!(reset(2));
        assert_eq!(similarity(0, 1), 1.);
        assert!(!mark(2, 0));
        assert!(!mark(1, 2048));
        assert!(mark(0, 2047));
        assert_eq!(similarity(0, 1), 0.);
        assert!(similarity(0, 2).is_nan());
        assert!(!reset(201));
        assert_eq!(pick(0, 3), 0);
    }
    #[test]
    fn ties_and_repeated_fingerprints() {
        reset(4);
        for (i, b) in [(0, 63), (0, 64), (1, 63), (1, 128), (2, 65), (3, 65)] {
            assert!(mark(i, b));
        }
        assert_eq!(similarity(0, 1), 1. / 3.);
        assert_eq!(pick(0, 10), 3);
        assert_eq!([selected(0), selected(1), selected(2)], [0, 2, 1]);
        assert_eq!(pick(1, 1), 1);
        assert_eq!(selected(0), 1);
        assert_eq!(selected(1), LIMIT);
    }
}
