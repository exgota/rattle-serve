//! SHA-256, of a stream and of eight equally long parts at once.

use std::simd::prelude::*;

const FIRST: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

const ROUNDS: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
    0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
    0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
    0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn compress(state: &mut [u32; 8], block: &[u8]) {
    let mut words = [0u32; 64];
    for (word, bytes) in words.iter_mut().zip(block.chunks_exact(4)) {
        *word = (bytes[0] as u32) << 24 | (bytes[1] as u32) << 16 | (bytes[2] as u32) << 8 | bytes[3] as u32;
    }
    for t in 16..64 {
        let (a, b) = (words[t - 15], words[t - 2]);
        let low = a.rotate_right(7) ^ a.rotate_right(18) ^ a >> 3;
        let high = b.rotate_right(17) ^ b.rotate_right(19) ^ b >> 10;
        words[t] = words[t - 16].wrapping_add(low).wrapping_add(words[t - 7]).wrapping_add(high);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for t in 0..64 {
        let one = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let first = h.wrapping_add(one).wrapping_add(e & f ^ !e & g).wrapping_add(ROUNDS[t]).wrapping_add(words[t]);
        let zero = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let second = zero.wrapping_add(a & b ^ a & c ^ b & c);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(first);
        d = c;
        c = b;
        b = a;
        a = first.wrapping_add(second);
    }
    for (old, new) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *old = old.wrapping_add(new);
    }
}

pub struct Sha256 {
    state: [u32; 8],
    rest: Vec<u8>,
    length: u64,
}

impl Sha256 {
    pub fn new() -> Sha256 {
        Sha256 { state: FIRST, rest: Vec::new(), length: 0 }
    }

    pub fn add(&mut self, bytes: &[u8]) {
        self.length += bytes.len() as u64;
        let mut from = bytes;
        if !self.rest.is_empty() {
            let count = (64 - self.rest.len()).min(from.len());
            self.rest.extend_from_slice(&from[..count]);
            from = &from[count..];
            if self.rest.len() < 64 {
                return;
            }
            compress(&mut self.state, &self.rest);
            self.rest.clear();
        }
        let blocks = from.len() / 64 * 64;
        for block in from[..blocks].chunks_exact(64) {
            compress(&mut self.state, block);
        }
        self.rest.extend_from_slice(&from[blocks..]);
    }

    pub fn finish(mut self) -> [u32; 8] {
        let bits = self.length * 8;
        self.rest.push(0x80);
        while self.rest.len() % 64 != 56 {
            self.rest.push(0);
        }
        for place in 0..8 {
            self.rest.push((bits >> (56 - 8 * place)) as u8);
        }
        for block in self.rest.chunks_exact(64) {
            compress(&mut self.state, block);
        }
        self.state
    }
}

pub fn digest_words(words: &[u32]) -> [u32; 8] {
    let mut hash = Sha256::new();
    for word in words {
        hash.add(&word.to_le_bytes());
    }
    hash.finish()
}

pub fn hexadecimal(digest: &[u32; 8]) -> String {
    let mut text = String::new();
    for word in digest {
        text.push_str(&format!("{word:08x}"));
    }
    text
}

type Lanes = Simd<u32, 8>;

#[inline]
fn turn(x: Lanes, right: u32, left: u32) -> Lanes {
    x >> Simd::splat(right) | x << Simd::splat(left)
}

fn compress_lanes(state: &mut [Lanes; 8], first: &[Lanes; 16]) {
    let mut words = [Lanes::splat(0); 64];
    words[..16].copy_from_slice(first);
    for t in 16..64 {
        let (a, b) = (words[t - 15], words[t - 2]);
        let low = turn(a, 7, 25) ^ turn(a, 18, 14) ^ a >> Simd::splat(3);
        let high = turn(b, 17, 15) ^ turn(b, 19, 13) ^ b >> Simd::splat(10);
        words[t] = words[t - 16] + low + words[t - 7] + high;
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for t in 0..64 {
        let one = turn(e, 6, 26) ^ turn(e, 11, 21) ^ turn(e, 25, 7);
        let first = h + one + (g ^ e & (f ^ g)) + Simd::splat(ROUNDS[t]) + words[t];
        let zero = turn(a, 2, 30) ^ turn(a, 13, 19) ^ turn(a, 22, 10);
        let second = zero + (a & b | c & (a | b));
        h = g;
        g = f;
        f = e;
        e = d + first;
        d = c;
        c = b;
        b = a;
        a = first + second;
    }
    let new = [a, b, c, d, e, f, g, h];
    for index in 0..8 {
        state[index] = state[index] + new[index];
    }
}

/// The words of one part, and the words of the eight that `digest_parts` takes.
pub const PART_WORDS: usize = 1 << 14;
pub const PARTS_WORDS: usize = 8 * PART_WORDS;

/// The SHA-256 of each of eight parts of 64 KiB, whose words are little-endian.
pub fn digest_parts(words: &[u32]) -> [[u32; 8]; 8] {
    let parts: Vec<&[u32]> = words.chunks_exact(PART_WORDS).collect();
    let mut state = [Lanes::splat(0); 8];
    for index in 0..8 {
        state[index] = Lanes::splat(FIRST[index]);
    }
    let mut block = [Lanes::splat(0); 16];
    for start in (0..PART_WORDS).step_by(16) {
        for t in 0..16 {
            let at = start + t;
            let x = Lanes::from_array([parts[0][at], parts[1][at], parts[2][at], parts[3][at], parts[4][at], parts[5][at], parts[6][at], parts[7][at]]);
            let mask = Lanes::splat(0x00ff_00ff);
            block[t] = turn(x & mask, 8, 24) | turn(x, 24, 8) & mask;
        }
        compress_lanes(&mut state, &block);
    }
    for t in 0..16 {
        block[t] = Lanes::splat(match t {
            0 => 0x8000_0000,
            15 => 32 * PART_WORDS as u32,
            _ => 0,
        });
    }
    compress_lanes(&mut state, &block);
    let mut digests = [[0u32; 8]; 8];
    for index in 0..8 {
        let lanes = state[index].to_array();
        for part in 0..8 {
            digests[part][index] = lanes[part];
        }
    }
    digests
}
