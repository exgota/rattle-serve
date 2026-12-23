//! Rows of Q8_0, Q6_K and Q4_K as sums of ternary rows, for the draft layer, so that the proved kernels can multiply it.
//!
//! A weight becomes a whole number from -13 to 13 times a scale for each 128 weights, and such a number is
//! `a + 3 * b + 9 * c` with `a`, `b` and `c` from -1 to 1. Rows are transformed first, as the model's own ternary rows are:
//! the transform spreads large weights, and the inputs' transform undoes it. A draft is only a proposal, so nothing that the
//! engine prints rests on how near these rows are to the file's.

use crate::gguf::{TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};
use crate::math;
use proved_ptq1::{BLOCK_WEIGHTS, BLOCK_WORDS};

/// The weights and the bytes of a block of a type, if this file reads it.
fn block_size(kind: u32) -> Option<(usize, usize)> {
    match kind {
        TYPE_Q8_0 => Some((32, 34)),
        TYPE_Q4_K => Some((256, 144)),
        TYPE_Q6_K => Some((256, 210)),
        _ => None,
    }
}

/// The bytes of a row of this many weights, or 0 if there is no such row.
pub fn row_bytes(kind: u32, weights: usize) -> usize {
    match block_size(kind) {
        Some((size, bytes)) if weights % size == 0 => weights / size * bytes,
        _ => 0,
    }
}

/// How many scales are tried for each block.
const TRIES: usize = 16;

fn half_at(block: &[u8], at: usize) -> f32 {
    math::from_half(block[at] as u32 | (block[at + 1] as u32) << 8)
}

/// A scale as a half, and then 32 signed bytes.
fn read_q8_0(block: &[u8], to: &mut [f32]) {
    let scale = half_at(block, 0);
    for (to, byte) in to.iter_mut().zip(&block[2..]) {
        *to = *byte as i8 as f32 * scale;
    }
}

/// What scales and least weights are times, then eight pairs of these with six bits each, and 256 weights of four bits.
fn read_q4_k(block: &[u8], to: &mut [f32]) {
    let (scale, least) = (half_at(block, 0), half_at(block, 2));
    let (pairs, weights) = block[4..].split_at(12);
    for (part, to) in to.chunks_exact_mut(32).enumerate() {
        let (own_scale, own_least) = if part < 4 {
            (pairs[part] & 63, pairs[part + 4] & 63)
        } else {
            (pairs[part + 4] & 15 | pairs[part - 4] >> 6 << 4, pairs[part + 4] >> 4 | pairs[part] >> 6 << 4)
        };
        let (scale, least) = (scale * own_scale as f32, least * own_least as f32);
        for (place, to) in to.iter_mut().enumerate() {
            let byte = weights[part / 2 * 32 + place];
            *to = scale * (if part % 2 == 0 { byte & 15 } else { byte >> 4 }) as f32 - least;
        }
    }
}

/// The low four bits of 256 weights, their high two, a scale for each 16 of them and what the scales are times.
fn read_q6_k(block: &[u8], to: &mut [f32]) {
    let scale = half_at(block, 208);
    for (index, to) in to.iter_mut().enumerate() {
        let (half, part, place) = (index / 128, index % 128 / 32, index % 32);
        let low = block[half * 64 + part % 2 * 32 + place] >> (part / 2 * 4) & 15;
        let high = block[128 + half * 32 + place] >> (part * 2) & 3;
        let own_scale = block[192 + index / 16] as i8 as f32;
        *to = scale * own_scale * ((low | high << 4) as f32 - 32.0);
    }
}

/// The weights of a row.
fn read_row(kind: u32, bytes: &[u8], to: &mut [f32]) {
    let Some((size, length)) = block_size(kind) else { return };
    for (block, to) in bytes.chunks_exact(length).zip(to.chunks_exact_mut(size)) {
        match kind {
            TYPE_Q8_0 => read_q8_0(block, to),
            TYPE_Q4_K => read_q4_k(block, to),
            _ => read_q6_k(block, to),
        }
    }
}

/// The nearest whole number of scales, within `most`.
fn whole(weight: f32, inverse: f32, most: f32) -> f32 {
    (weight * inverse).round_ties_even().clamp(-most, most)
}

/// The scale with the least squared error, as a half.
fn scale_of(weights: &[f32], most: f32) -> u32 {
    let mut largest = 0f32;
    for weight in weights {
        largest = largest.max(weight.abs());
    }
    let mut best = (f32::INFINITY, 0);
    for index in 0..TRIES {
        let half = math::to_half(largest / most * (0.5 + 0.6 * index as f32 / TRIES as f32));
        let scale = math::from_half(half);
        if scale == 0.0 {
            continue;
        }
        let inverse = 1.0 / scale;
        let mut error = 0f32;
        for weight in weights {
            let rest = weight - whole(*weight, inverse, most) * scale;
            error += rest * rest;
        }
        if error < best.0 {
            best = (error, half);
        }
    }
    best.1
}

/// A PTQ1_0 block of 128 digits, which are 0, 1 and 2, and a scale.
fn block_of(digits: &[u32], half: u32) -> [u32; BLOCK_WORDS] {
    let mut bytes = [0u32; 26];
    for (place, byte) in bytes.iter_mut().enumerate() {
        let digit = |turn: usize| match place {
            0..16 => digits[turn * 16 + place],
            16..24 => digits[80 + turn * 8 + place - 16],
            _ => if turn < 4 { digits[120 + turn * 2 + place - 24] } else { 0 },
        };
        let mut number = 0;
        for turn in 0..5 {
            number = 3 * number + digit(turn);
        }
        *byte = (number * 256).div_ceil(243);
    }
    let mut words = [0u32; BLOCK_WORDS];
    for (place, byte) in bytes.iter().enumerate() {
        words[place / 4] |= byte << (8 * (place % 4));
    }
    words[6] |= half << 16;
    words
}

/// The PTQ1_0 blocks of plane `plane` of `planes` of a row. Plane 0 has the smallest scale.
pub fn blocks_of_row(kind: u32, bytes: &[u8], signs: &[f32], transform: usize, plane: usize, planes: usize, to: &mut [u32]) {
    let mut row = vec![0f32; signs.len()];
    let mut turned = vec![0f32; signs.len()];
    read_row(kind, bytes, &mut row);
    math::transform_signed(&mut turned, &row, signs, transform);
    let power = 3u32.pow(plane as u32);
    let most = (3u32.pow(planes as u32) / 2) as f32;
    for (weights, to) in turned.chunks_exact(BLOCK_WEIGHTS).zip(to.chunks_exact_mut(BLOCK_WORDS)) {
        let half = scale_of(weights, most);
        let scale = math::from_half(half);
        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        let mut digits = [0u32; BLOCK_WEIGHTS];
        for (digit, weight) in digits.iter_mut().zip(weights) {
            *digit = (whole(*weight, inverse, most) + most) as u32 / power % 3;
        }
        to.copy_from_slice(&block_of(&digits, math::to_half(scale * power as f32)));
    }
}
