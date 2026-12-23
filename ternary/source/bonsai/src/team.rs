//! Threads that run the same program in step. They claim pieces of the work, and exchange the results.

use std::ops::Range;
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The part of `total` things that is a thread's own.
pub fn part(total: usize, thread: usize, threads: usize) -> Range<usize> {
    total * thread / threads..total * (thread + 1) / threads
}

/// A counter with a cache line to itself.
struct Counter {
    _before: [u64; 8],
    value: AtomicUsize,
    _after: [u64; 8],
}

impl Counter {
    fn new() -> Counter {
        Counter { _before: [0; 8], value: AtomicUsize::new(0), _after: [0; 8] }
    }
}

pub struct Team {
    pub threads: usize,
    arrived: Counter,
    round: Counter,
    /// How many pieces of each thread's part have been claimed since the threads last met.
    claimed: Vec<Counter>,
    /// The results of each piece, in two sets that take turns: once a thread writes to a set again, all have passed the
    /// other set's meeting, and so they are done with this one.
    shards: [Vec<RwLock<Vec<u32>>>; 2],
}

/// The most pieces between two meetings.
pub const MOST_PIECES: usize = 4096;

/// How often a thread looks before it lets others run, which takes some 30 microseconds. The thread that it waits for may be
/// waiting for this very processor.
const LOOKS: u32 = 1 << 9;

impl Team {
    pub fn new(threads: usize) -> Team {
        let shards = || (0..MOST_PIECES.max(threads)).map(|_| RwLock::new(Vec::new())).collect();
        Team { threads, arrived: Counter::new(), round: Counter::new(), claimed: (0..threads).map(|_| Counter::new()).collect(), shards: [shards(), shards()] }
    }

    /// Returns once every thread has called it.
    pub fn meet(&self) {
        if self.threads == 1 {
            self.claimed[0].value.store(0, Ordering::Relaxed);
            return;
        }
        let round = self.round.value.load(Ordering::Acquire);
        if self.arrived.value.fetch_add(1, Ordering::AcqRel) + 1 == self.threads {
            self.arrived.value.store(0, Ordering::Relaxed);
            for claimed in &self.claimed {
                claimed.value.store(0, Ordering::Relaxed);
            }
            self.round.value.store(round.wrapping_add(1), Ordering::Release);
            return;
        }
        let mut looks = 0u32;
        while self.round.value.load(Ordering::Acquire) == round {
            std::hint::spin_loop();
            looks += 1;
            if looks == LOOKS {
                looks = 0;
                std::thread::yield_now();
            }
        }
    }

    /// Does the pieces of a thread's part, and then those of the others' parts that nobody has claimed. Which thread does a
    /// piece must not matter to its result. All threads have to meet before they share another work.
    pub fn share(&self, thread: usize, pieces: usize, mut work: impl FnMut(usize)) {
        for other in 0..self.threads {
            let owner = (thread + other) % self.threads;
            let own = part(pieces, owner, self.threads);
            loop {
                let index = self.claimed[owner].value.fetch_add(1, Ordering::Relaxed);
                if index >= own.len() {
                    break;
                }
                work(own.start + index);
            }
        }
    }

    /// Fills the results of a piece.
    pub fn fill(&self, set: usize, piece: usize, length: usize, work: impl FnOnce(&mut [u32])) {
        let mut shard = self.shards[set][piece].write().unwrap();
        shard.resize(length, 0);
        work(&mut shard);
    }

    /// Shows the results of a piece.
    pub fn read(&self, set: usize, piece: usize, work: impl FnOnce(&[u32])) {
        work(&self.shards[set][piece].read().unwrap());
    }
}
