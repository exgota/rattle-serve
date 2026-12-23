//! Float operations with one fixed order each. A result depends on one token's numbers only: not on how many tokens a
//! batch has, or on which thread does it. The orders are those of ggml's AVX-512 code where that has a fixed one.

use crate::bits::{bits_of_8, bits_of_16, bits_of_32, floats_of_8, floats_of_16, floats_of_32, reals_of_8};
use crate::elementary::{exp, ln, turn_of};
use std::simd::prelude::*;
use std::simd::{StdFloat, ToBytes, simd_swizzle};

type Wide = Simd<f32, 16>;
type Half = Simd<f32, 8>;

/// The sum of 16 lanes, in halves: 8, 4, 2 and 1.
#[inline]
fn sum_of_lanes(x: Wide) -> f32 {
    let x = x.to_array();
    let mut eight = [0f32; 8];
    for index in 0..8 {
        eight[index] = x[index] + x[index + 8];
    }
    let four = [eight[0] + eight[4], eight[1] + eight[5], eight[2] + eight[6], eight[3] + eight[7]];
    (four[0] + four[2]) + (four[1] + four[3])
}

/// The sums of products of two rows with the same numbers, for a length that 64 divides. Four sums of 16 lanes take turns.
pub fn two_dots(rows: [&[f32]; 2], x: &[f32]) -> [f32; 2] {
    assert!(rows[0].len() == x.len() && rows[1].len() == x.len() && x.len() % 64 == 0);
    let zero = Wide::splat(0.0);
    let (mut a, mut b, mut c, mut d) = (zero, zero, zero, zero);
    let (mut e, mut f, mut g, mut h) = (zero, zero, zero, zero);
    for ((one, other), x) in rows[0].chunks_exact(64).zip(rows[1].chunks_exact(64)).zip(x.chunks_exact(64)) {
        macro_rules! at {
            ($first:ident $second:ident $from:literal $to:literal) => {
                let x = Wide::from_slice(&x[$from..$to]);
                $first = Wide::from_slice(&one[$from..$to]).mul_add(x, $first);
                $second = Wide::from_slice(&other[$from..$to]).mul_add(x, $second);
            };
        }
        at!(a e 0 16);
        at!(b f 16 32);
        at!(c g 32 48);
        at!(d h 48 64);
    }
    [sum_of_lanes((a + c) + (b + d)), sum_of_lanes((e + g) + (f + h))]
}

/// The same as ggml has it for short floats, for a length that 32 divides: two sums of 16 lanes take turns.
pub fn two_dots_short(rows: [&[f32]; 2], x: &[f32]) -> [f32; 2] {
    assert!(rows[0].len() == x.len() && rows[1].len() == x.len() && x.len() % 32 == 0);
    let zero = Wide::splat(0.0);
    let (mut a, mut b, mut c, mut d) = (zero, zero, zero, zero);
    for ((one, other), x) in rows[0].chunks_exact(32).zip(rows[1].chunks_exact(32)).zip(x.chunks_exact(32)) {
        let (low, high) = (Wide::from_slice(&x[..16]), Wide::from_slice(&x[16..]));
        a = Wide::from_slice(&one[..16]).mul_add(low, a);
        b = Wide::from_slice(&one[16..]).mul_add(high, b);
        c = Wide::from_slice(&other[..16]).mul_add(low, c);
        d = Wide::from_slice(&other[16..]).mul_add(high, d);
    }
    let both = |a: Wide, b: Wide| (sum_of_lanes(a) as f64 + sum_of_lanes(b) as f64) as f32;
    [both(a, b), both(c, d)]
}

/// Floats rounded to their upper halves, and to even ones between two.
pub fn round_short(to: &mut [f32], x: &[f32]) {
    for (to, x) in to.iter_mut().zip(x) {
        let bits = x.to_bits();
        *to = f32::from_bits(bits.wrapping_add(0x7fff + (bits >> 16 & 1)) & 0xffff_0000);
    }
}

/// The sum of squares, each rounded to an `f32` and added as an `f64`, in eight sums that take turns.
fn sum_of_squares(x: &[f32]) -> f64 {
    assert!(x.len() % 8 == 0);
    let mut sums = Simd::<f64, 8>::splat(0.0);
    for part in x.chunks_exact(8) {
        let x = Half::from_slice(part);
        sums += widen(x * x);
    }
    let x = sums.to_array();
    ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]))
}

/// Eight floats of at least zero that are normal or zero, as `f64`.
#[inline]
fn widen(x: Half) -> Simd<f64, 8> {
    let bits: Simd<u64, 8> = bits_of_8(x).cast();
    // The exponent's bias grows by 896, which a product with 2 to the 896 and back gives zero too.
    reals_of_8(bits << Simd::splat(29)) * Simd::splat(f64::from_bits((1023 + 896) << 52))
}

/// `x / sqrt(mean of squares + epsilon) * weight`
pub fn root_mean_square_norm(x: &mut [f32], weight: &[f32], epsilon: f32) {
    let mean = (sum_of_squares(x) / x.len() as f64) as f32;
    let scale = Wide::splat(1.0 / (mean + epsilon).sqrt());
    assert!(x.len() == weight.len() && x.len() % 16 == 0);
    for (x, weight) in x.chunks_exact_mut(16).zip(weight.chunks_exact(16)) {
        (Wide::from_slice(x) * scale * Wide::from_slice(weight)).copy_to_slice(x);
    }
}

/// `x / max(sqrt(sum of squares), epsilon)`
pub fn length_norm(x: &mut [f32], epsilon: f32) {
    let length = (sum_of_squares(x) as f32).sqrt();
    let scale = Wide::splat(1.0 / if length > epsilon { length } else { epsilon });
    for x in x.chunks_exact_mut(16) {
        (Wide::from_slice(x) * scale).copy_to_slice(x);
    }
}

macro_rules! powers {
    ($exp:ident $silu:ident $Lanes:ident $N:literal $bits:ident $floats:ident) => {
        /// `exp` of each lane, by the polynomial and the order of ggml's AVX-512 code. Large lanes give infinity, and small
        /// ones numbers below the normal ones and then zero.
        #[inline(always)]
        fn $exp(x: $Lanes) -> $Lanes {
            let x = x.simd_max($Lanes::splat(-110.0)).simd_min($Lanes::splat(110.0));
            let magic = $Lanes::splat(12582912.0);
            let z = x.mul_add($Lanes::splat(f32::from_bits(0x3fb8_aa3b)), magic);
            let n = z - magic;
            let b = n.mul_add($Lanes::splat(f32::from_bits(0xb5bf_be8e)), n.mul_add($Lanes::splat(f32::from_bits(0xbf31_7200)), x));
            let u = b * b;
            let low = $Lanes::splat(f32::from_bits(0x3c07_2010)).mul_add(b, $Lanes::splat(f32::from_bits(0x3d2b_9f17)));
            let middle = $Lanes::splat(f32::from_bits(0x3e2a_af33)).mul_add(b, $Lanes::splat(f32::from_bits(0x3eff_fedb)));
            let high = $Lanes::splat(f32::from_bits(0x3f7f_fff6)).mul_add(b, $Lanes::splat(1.0));
            let j = low.mul_add(u, middle).mul_add(u, high);
            // Times 2 to the n in two steps, of which only the second one rounds.
            let n: Simd<i32, $N> = ($bits(z) - Simd::splat(0x4b40_0000)).cast();
            let half = n >> Simd::splat(1);
            let power = |n: Simd<i32, $N>| $floats((n + Simd::splat(127)).cast::<u32>() << Simd::splat(23));
            j * power(half) * power(n - half)
        }

        #[inline(always)]
        fn $silu(x: $Lanes) -> $Lanes {
            x / ($Lanes::splat(1.0) + $exp(-x))
        }
    };
}

powers!(exp_lanes silu_lanes Wide 16 bits_of_16 floats_of_16);

/// `x / (1 + exp(-x))`
pub fn silu(x: &mut [f32]) {
    for x in x.chunks_exact_mut(16) {
        silu_lanes(Wide::from_slice(x)).copy_to_slice(x);
    }
}

/// `to = silu(gate) * x`
pub fn silu_times(to: &mut [f32], gate: &[f32], x: &[f32]) {
    for ((to, gate), x) in to.chunks_exact_mut(16).zip(gate.chunks_exact(16)).zip(x.chunks_exact(16)) {
        (silu_lanes(Wide::from_slice(gate)) * Wide::from_slice(x)).copy_to_slice(to);
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// How much of a head's state stays: `exp(a * ln(1 + exp(x)))`
pub fn decay(x: f32, a: f32) -> f32 {
    let softplus = if x > 20.0 { x } else { ln(1.0 + exp(x)) };
    exp(a * softplus)
}

/// The causal convolution of four tokens' numbers with their weights, the oldest first.
pub fn convolve(to: &mut [f32], window: [&[f32]; 4], weights: [&[f32]; 4]) {
    for (index, to) in to.chunks_exact_mut(16).enumerate() {
        let part = index * 16..index * 16 + 16;
        let mut sum = Wide::from_slice(&window[0][part.clone()]) * Wide::from_slice(&weights[0][part.clone()]);
        for place in 1..4 {
            sum += Wide::from_slice(&window[place][part.clone()]) * Wide::from_slice(&weights[place][part.clone()]);
        }
        sum.copy_to_slice(to);
    }
}

/// The side of a head's state.
pub const SIDE: usize = 128;

/// What a token did to a head's state: enough to do it again.
#[derive(Clone, Copy)]
pub struct Change<'a> {
    pub key: &'a [f32],
    pub keep: f32,
    pub deltas: &'a [f32],
}

/// What a head gets from a token.
#[derive(Clone, Copy)]
pub struct Step<'a> {
    pub key: &'a [f32],
    pub query: &'a [f32],
    pub value: &'a [f32],
    pub keep: f32,
    pub rate: f32,
}

/// The rows of a state that are worked on together.
const ROWS: usize = 8;

/// The sum of the lanes of each of eight vectors, in halves: 4, 2 and 1.
#[inline(always)]
fn sums_of_eights(x: &[Half; ROWS]) -> Half {
    let fours = |a: Half, b: Half| simd_swizzle!(a, b, [0, 1, 2, 3, 8, 9, 10, 11]) + simd_swizzle!(a, b, [4, 5, 6, 7, 12, 13, 14, 15]);
    let twos = |a: Half, b: Half| simd_swizzle!(a, b, [0, 1, 4, 5, 8, 9, 12, 13]) + simd_swizzle!(a, b, [2, 3, 6, 7, 10, 11, 14, 15]);
    let (a, b) = (twos(fours(x[0], x[1]), fours(x[2], x[3])), twos(fours(x[4], x[5]), fours(x[6], x[7])));
    simd_swizzle!(a, b, [0, 2, 4, 6, 8, 10, 12, 14]) + simd_swizzle!(a, b, [1, 3, 5, 7, 9, 11, 13, 15])
}

/// The sum of a row's products: that of `two_dots` with eight sums of eight lanes that take turns, up to its last eight.
#[inline(always)]
fn sum_of_parts(a: Wide, b: Wide, c: Wide, d: Wide) -> Half {
    let sum = (a + c) + (b + d);
    simd_swizzle!(sum, [0, 1, 2, 3, 4, 5, 6, 7]) + simd_swizzle!(sum, [8, 9, 10, 11, 12, 13, 14, 15])
}

/// Multiplies a row by `keep`, and gives the sum of its products with `key`.
#[inline(always)]
fn keep_row(row: &mut [f32], keep: Wide, key: &[f32]) -> Half {
    let zero = Wide::splat(0.0);
    let (mut a, mut b, mut c, mut d) = (zero, zero, zero, zero);
    for (row, key) in row.chunks_exact_mut(64).zip(key.chunks_exact(64)) {
        macro_rules! at {
            ($sum:ident $from:literal $to:literal) => {
                let new = Wide::from_slice(&row[$from..$to]) * keep;
                new.copy_to_slice(&mut row[$from..$to]);
                $sum = new.mul_add(Wide::from_slice(&key[$from..$to]), $sum);
            };
        }
        at!(a 0 16);
        at!(b 16 32);
        at!(c 32 48);
        at!(d 48 64);
    }
    sum_of_parts(a, b, c, d)
}

/// Adds `delta * key` to a row, and gives the sum of its products with `query`. Then, on the same way through the row, it
/// is `keep_row` for the next token.
#[inline(always)]
fn add_to_row(row: &mut [f32], delta: Wide, key: &[f32], query: &[f32], keep: Wide, next_key: &[f32]) -> (Half, Half) {
    let zero = Wide::splat(0.0);
    let (mut a, mut b, mut c, mut d) = (zero, zero, zero, zero);
    let (mut e, mut f, mut g, mut h) = (zero, zero, zero, zero);
    for (((row, key), query), next_key) in row.chunks_exact_mut(64).zip(key.chunks_exact(64)).zip(query.chunks_exact(64)).zip(next_key.chunks_exact(64)) {
        macro_rules! at {
            ($sum:ident $next:ident $from:literal $to:literal) => {
                let new = Wide::from_slice(&key[$from..$to]).mul_add(delta, Wide::from_slice(&row[$from..$to]));
                $sum = new.mul_add(Wide::from_slice(&query[$from..$to]), $sum);
                let kept = new * keep;
                kept.copy_to_slice(&mut row[$from..$to]);
                $next = kept.mul_add(Wide::from_slice(&next_key[$from..$to]), $next);
            };
        }
        at!(a e 0 16);
        at!(b f 16 32);
        at!(c g 32 48);
        at!(d h 48 64);
    }
    (sum_of_parts(a, b, c, d), sum_of_parts(e, f, g, h))
}

/// Some tokens' steps of a head's state, some rows after the others, since no row depends on another one. First come
/// `past`, which were done before on this state, again: the same operations in the same order, so the same bits. If
/// `saves_past`, the state that stays is the one after them, and else the one after all `steps`. For a token, a row becomes
/// `row * keep`, its delta is `(value - row . key) * rate`, then it becomes `row + delta * key`, and it gives `row . query`.
/// `deltas` and `out` get a number for each token and then for each row.
pub fn step_head(state: &mut [f32], past: &[Change], steps: &[Step], saves_past: bool, deltas: &mut [f32], out: &mut [f32]) {
    let scale = Half::splat(1.0 / (SIDE as f32).sqrt());
    let mut rows = [0f32; ROWS * SIDE];
    for (block, state) in state.chunks_exact_mut(ROWS * SIDE).enumerate() {
        let first = block * ROWS;
        rows.copy_from_slice(state);
        for change in past {
            let keep = Wide::splat(change.keep);
            for (row, delta) in rows.chunks_exact_mut(SIDE).zip(&change.deltas[first..first + ROWS]) {
                let delta = Wide::splat(*delta);
                for (x, key) in row.chunks_exact_mut(16).zip(change.key.chunks_exact(16)) {
                    Wide::from_slice(key).mul_add(delta, Wide::from_slice(x) * keep).copy_to_slice(x);
                }
            }
        }
        if saves_past {
            state.copy_from_slice(&rows);
        }
        let mut sums = [Half::splat(0.0); ROWS];
        if let Some(step) = steps.first() {
            for (row, sum) in rows.chunks_exact_mut(SIDE).zip(sums.iter_mut()) {
                *sum = keep_row(row, Wide::splat(step.keep), step.key);
            }
        }
        for (token, step) in steps.iter().enumerate() {
            let own = token * SIDE + first..token * SIDE + first + ROWS;
            let delta = (Half::from_slice(&step.value[first..first + ROWS]) - sums_of_eights(&sums)) * Half::splat(step.rate);
            delta.copy_to_slice(&mut deltas[own.clone()]);
            // After the last token, the rows stay as they are.
            let (keep, next_key) = steps.get(token + 1).map_or((1.0, step.key), |next| (next.keep, next.key));
            let mut results = [Half::splat(0.0); ROWS];
            for (((row, sum), result), delta) in rows.chunks_exact_mut(SIDE).zip(sums.iter_mut()).zip(results.iter_mut()).zip(delta.to_array()) {
                (*result, *sum) = add_to_row(row, Wide::splat(delta), step.key, step.query, Wide::splat(keep), next_key);
            }
            (sums_of_eights(&results) * scale).copy_to_slice(&mut out[own]);
        }
        if !saves_past {
            state.copy_from_slice(&rows);
        }
    }
}

/// The normalized Walsh-Hadamard transform of each `block` numbers, times `signs` before it.
pub fn transform_signed(to: &mut [f32], x: &[f32], signs: &[f32], block: usize) {
    assert!(to.len() == x.len() && to.len() == signs.len());
    let scale = Wide::splat(1.0 / (block as f32).sqrt());
    for ((to, x), signs) in to.chunks_exact_mut(16).zip(x.chunks_exact(16)).zip(signs.chunks_exact(16)) {
        (Wide::from_slice(x) * Wide::from_slice(signs) * scale).copy_to_slice(to);
    }
    for block in to.chunks_exact_mut(block) {
        butterflies(block);
    }
}

/// The normalized transform, and then a product with `signs`, which undoes `transform_signed`.
pub fn undo_transform(x: &mut [f32], signs: &[f32], block: usize) {
    scale_all(x, 1.0 / (block as f32).sqrt());
    for block in x.chunks_exact_mut(block) {
        butterflies(block);
    }
    for (x, sign) in x.iter_mut().zip(signs) {
        *x *= *sign;
    }
}

/// All rounds of sums and differences, of numbers 1, 2, 4 and so on apart, in this order. Two rounds go together where they
/// can, which are the same operations.
fn butterflies(x: &mut [f32]) {
    // Splitting 16 numbers into the even and the odd ones moves each place's bits around by one. After four rounds they
    // are back.
    for part in x.chunks_exact_mut(16) {
        let mut low = Half::from_slice(&part[..8]);
        let mut high = Half::from_slice(&part[8..]);
        for _ in 0..4 {
            let even = simd_swizzle!(low, high, [0, 2, 4, 6, 8, 10, 12, 14]);
            let odd = simd_swizzle!(low, high, [1, 3, 5, 7, 9, 11, 13, 15]);
            low = even + odd;
            high = even - odd;
        }
        low.copy_to_slice(&mut part[..8]);
        high.copy_to_slice(&mut part[8..]);
    }
    let mut distance = 16;
    while 4 * distance <= x.len() {
        for part in x.chunks_exact_mut(4 * distance) {
            let (low, high) = part.split_at_mut(2 * distance);
            let (first, second) = low.split_at_mut(distance);
            let (third, fourth) = high.split_at_mut(distance);
            let rows = first.chunks_exact_mut(16).zip(second.chunks_exact_mut(16)).zip(third.chunks_exact_mut(16).zip(fourth.chunks_exact_mut(16)));
            for ((first, second), (third, fourth)) in rows {
                let (a, b) = (Wide::from_slice(first), Wide::from_slice(second));
                let (c, d) = (Wide::from_slice(third), Wide::from_slice(fourth));
                let (e, f, g, h) = (a + b, a - b, c + d, c - d);
                (e + g).copy_to_slice(first);
                (f + h).copy_to_slice(second);
                (e - g).copy_to_slice(third);
                (f - h).copy_to_slice(fourth);
            }
        }
        distance *= 4;
    }
    if distance < x.len() {
        for part in x.chunks_exact_mut(2 * distance) {
            let (low, high) = part.split_at_mut(distance);
            for (low, high) in low.chunks_exact_mut(16).zip(high.chunks_exact_mut(16)) {
                let (u, v) = (Wide::from_slice(low), Wide::from_slice(high));
                (u + v).copy_to_slice(low);
                (u - v).copy_to_slice(high);
            }
        }
    }
}

/// The nearest half to a float of at least zero, and the even one of two. It isn't for floats that are too large.
pub fn to_half(x: f32) -> u32 {
    let magnitude = x.to_bits() & 0x7fff_ffff;
    let sign = x.to_bits() >> 16 & 0x8000;
    if magnitude < 0x3880_0000 {
        // Below the normal halves, whose last bit is worth 2 to the -24, as that of a float from 0.5 to 1 is.
        return sign | (f32::from_bits(magnitude) + 0.5).to_bits() - 0x3f00_0000;
    }
    let above = magnitude - 0x3800_0000;
    sign | (above + 0x0fff + (above >> 13 & 1)) >> 13
}

pub fn from_half(half: u32) -> f32 {
    f32::from_bits((half & 0x7fff) << 13 | (half & 0x8000) << 16) * f32::from_bits(0x7780_0000)
}

/// Inputs as the kernels take them. Each 128 numbers become 40 words: signed bytes, the negated sum of each 32, and the
/// scale of each 32 after a turn through a half.
pub fn quantize(to: &mut [u32], x: &[f32]) {
    assert!(x.len() % 128 == 0 && to.len() == x.len() / 128 * 40);
    let magic = Simd::<f32, 32>::splat(12582912.0);
    for (record, x) in to.chunks_exact_mut(40).zip(x.chunks_exact(128)) {
        for (block, x) in x.chunks_exact(32).enumerate() {
            let x = Simd::<f32, 32>::from_slice(x);
            let largest = f32::from_bits((bits_of_32(x) & Simd::splat(0x7fff_ffff)).reduce_max());
            let scale = largest / 127.0;
            let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            let scaled = x * Simd::splat(inverse);
            // Halves away from zero: 0.5 with the number's sign, less its last bit, and then the fraction is cut off.
            let half = floats_of_32(bits_of_32(scaled) & Simd::splat(0x8000_0000) | Simd::splat(0x3eff_ffff));
            let whole = bits_of_32((scaled + half).trunc() + magic);
            let sum = whole.reduce_sum().wrapping_sub(0x4b40_0000u32.wrapping_mul(32));
            let bytes: Simd<u8, 32> = whole.cast();
            Simd::<u32, 8>::from_le_bytes(bytes).copy_to_slice(&mut record[block * 8..block * 8 + 8]);
            record[32 + block] = sum.wrapping_neg();
            record[36 + block] = from_half(to_half(scale)).to_bits();
        }
    }
}

/// Adds a panel's 32 outputs, which are bits, to floats.
#[inline]
pub fn add_bits(to: &mut [f32], bits: &[u32]) {
    for (to, bits) in to.chunks_exact_mut(16).zip(bits.chunks_exact(16)) {
        (Wide::from_slice(to) + floats_of_16(Simd::from_slice(bits))).copy_to_slice(to);
    }
}

#[inline]
pub fn copy_bits(to: &mut [f32], bits: &[u32]) {
    for (to, bits) in to.chunks_exact_mut(16).zip(bits.chunks_exact(16)) {
        floats_of_16(Simd::from_slice(bits)).copy_to_slice(to);
    }
}

/// The largest of 32 numbers, which are bits.
#[inline]
pub fn largest_of_panel(bits: &[u32]) -> f32 {
    let part = |index: usize| floats_of_8(Simd::from_slice(&bits[index * 8..index * 8 + 8]));
    let larger = |a: Half, b: Half| a.simd_gt(b).select(a, b);
    let mut largest = f32::NEG_INFINITY;
    for x in larger(larger(part(0), part(1)), larger(part(2), part(3))).to_array() {
        if x > largest {
            largest = x;
        }
    }
    largest
}

/// The sum of `exp(x - largest)` over numbers that are bits.
pub fn sum_of_powers(bits: &[u32], largest: f32) -> f32 {
    let mut sum = Half::splat(0.0);
    for bits in bits.chunks_exact(16) {
        let powers = exp_lanes(floats_of_16(Simd::from_slice(bits)) - Wide::splat(largest));
        sum += simd_swizzle!(powers, [0, 1, 2, 3, 4, 5, 6, 7]);
        sum += simd_swizzle!(powers, [8, 9, 10, 11, 12, 13, 14, 15]);
    }
    sum.to_array().iter().sum()
}

/// Two halves in each word: `low` in the low bits.
#[inline]
fn halves_of(words: Simd<u32, 8>) -> (Half, Half) {
    let scale = Half::splat(f32::from_bits(0x7780_0000));
    let size = Simd::splat(0x0fff_e000);
    let sign = Simd::splat(0x8000_0000);
    let low = words << Simd::splat(13) & size | words << Simd::splat(16) & sign;
    let high = words >> Simd::splat(3) & size | words & sign;
    (floats_of_8(low) * scale, floats_of_8(high) * scale)
}

/// 16 numbers as halves, in 8 words.
pub fn pack_halves(to: &mut [u32], x: &[f32]) {
    for (to, x) in to.chunks_exact_mut(8).zip(x.chunks_exact(16)) {
        for index in 0..8 {
            to[index] = to_half(x[index]) | to_half(x[index + 8]) << 16;
        }
    }
}

/// How many keys go through the exponential together, and how many of them make a chunk with its own sum.
const TILE: usize = 32;
const CHUNK: usize = 1024;
/// How many of a tile's keys or values are unpacked at a time.
const TURN: usize = 8;

/// The sum of 16 lanes, first of those in each four and then of the fours.
#[inline]
fn sum_of_fours(x: Wide) -> f32 {
    let x = x.to_array();
    let four = |at: usize| (x[at] + x[at + 2]) + (x[at + 1] + x[at + 3]);
    (four(0) + four(4)) + (four(8) + four(12))
}

/// The numbers of packed halves.
fn unpack_halves(to: &mut [f32], from: &[u32]) {
    for (to, from) in to.chunks_exact_mut(16).zip(from.chunks_exact(8)) {
        let (low, high) = halves_of(Simd::from_slice(from));
        low.copy_to_slice(&mut to[..8]);
        high.copy_to_slice(&mut to[8..]);
    }
}

/// The products of a query with four keys that follow each other.
#[inline]
fn dot_four_keys(query: &[f32], keys: &[f32]) -> [f32; 4] {
    let (first, rest) = keys.split_at(query.len());
    let (second, rest) = rest.split_at(query.len());
    let (third, fourth) = rest.split_at(query.len());
    let zero = Wide::splat(0.0);
    let (mut a, mut b, mut c, mut d) = (zero, zero, zero, zero);
    let rows = first.chunks_exact(16).zip(second.chunks_exact(16)).zip(third.chunks_exact(16).zip(fourth.chunks_exact(16)));
    for (x, ((first, second), (third, fourth))) in query.chunks_exact(16).zip(rows) {
        let x = Wide::from_slice(x);
        a = x.mul_add(Wide::from_slice(first), a);
        b = x.mul_add(Wide::from_slice(second), b);
        c = x.mul_add(Wide::from_slice(third), c);
        d = x.mul_add(Wide::from_slice(fourth), d);
    }
    // `sum_of_fours` of each: in every four lanes, those of the numbers 0 and 2 apart and then the two sums
    let pairs = |a: Wide, b: Wide| {
        simd_swizzle!(a, b, [0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29])
            + simd_swizzle!(a, b, [2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31])
    };
    let (ab, cd) = (pairs(a, b), pairs(c, d));
    let fours = simd_swizzle!(ab, cd, [0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30])
        + simd_swizzle!(ab, cd, [1, 3, 17, 19, 5, 7, 21, 23, 9, 11, 25, 27, 13, 15, 29, 31]);
    let eights = simd_swizzle!(fours, [0, 1, 2, 3, 8, 9, 10, 11]) + simd_swizzle!(fours, [4, 5, 6, 7, 12, 13, 14, 15]);
    (simd_swizzle!(eights, [0, 1, 2, 3]) + simd_swizzle!(eights, [4, 5, 6, 7])).to_array()
}

/// The product of a query with one key.
fn dot_key(query: &[f32], key: &[f32]) -> f32 {
    let mut sum = Wide::splat(0.0);
    for (x, key) in query.chunks_exact(16).zip(key.chunks_exact(16)) {
        sum = Wide::from_slice(x).mul_add(Wide::from_slice(key), sum);
    }
    sum_of_fours(sum)
}

/// `to = to * keep + weights . values`, one value after the other.
fn add_values(to: &mut [f32], keep: f32, weights: &[f32], values: &[f32]) {
    let size = to.len();
    let keep = Wide::splat(keep);
    for (block, to) in to.chunks_exact_mut(64).enumerate() {
        let mut a = Wide::from_slice(&to[..16]) * keep;
        let mut b = Wide::from_slice(&to[16..32]) * keep;
        let mut c = Wide::from_slice(&to[32..48]) * keep;
        let mut d = Wide::from_slice(&to[48..]) * keep;
        for (weight, value) in weights.iter().zip(values.chunks_exact(size)) {
            let weight = Wide::splat(*weight);
            let value = &value[block * 64..block * 64 + 64];
            a = weight.mul_add(Wide::from_slice(&value[..16]), a);
            b = weight.mul_add(Wide::from_slice(&value[16..32]), b);
            c = weight.mul_add(Wide::from_slice(&value[32..48]), c);
            d = weight.mul_add(Wide::from_slice(&value[48..]), d);
        }
        a.copy_to_slice(&mut to[..16]);
        b.copy_to_slice(&mut to[16..32]);
        c.copy_to_slice(&mut to[32..48]);
        d.copy_to_slice(&mut to[48..]);
    }
}

/// A largest score and a sum of powers, of one query.
#[derive(Clone, Copy)]
struct Score {
    largest: f32,
    sum: f32,
}

const NO_SCORE: Score = Score { largest: f32::NEG_INFINITY, sum: 0.0 };

/// The attention of some queries to the first keys and values that there are, for each query as many as `counts` says. What
/// a query gets doesn't depend on the others, which only share the unpacking. The order is that of openset-llm's
/// `attn-fast.inc`: tiles of 32 keys from the first one on update a largest score, a sum and a result, and chunks of 1024
/// keys are joined one after the other.
pub fn attend(to: &mut [f32], queries: &[f32], size: usize, keys: &[u32], values: &[u32], counts: &[usize]) {
    let words = size / 2;
    let most = counts.iter().copied().max().unwrap_or(0);
    assert!(size % 64 == 0 && to.len() == counts.len() * size && queries.len() == to.len() && keys.len() >= most * words && values.len() >= most * words);
    let mut scaled = queries.to_vec();
    scale_all(&mut scaled, 1.0 / (size as f32).sqrt());
    to.fill(0.0);
    let mut unpacked = vec![0f32; TURN * size];
    let mut parts = vec![0f32; to.len()];
    let mut all = vec![NO_SCORE; counts.len()];
    let mut own = vec![NO_SCORE; counts.len()];
    let mut scores = vec![[0f32; TILE]; counts.len()];
    let mut keeps = vec![0f32; counts.len()];
    for first in (0..most).step_by(TILE) {
        let end = most.min(first + TILE);
        // A few keys at a time meet all queries, and then a few values, so that they stay in the first cache.
        scores.fill([f32::NEG_INFINITY; TILE]);
        for start in (first..end).step_by(TURN) {
            let there = (end - start).min(TURN);
            unpack_halves(&mut unpacked[..there * size], &keys[start * words..(start + there) * words]);
            for (query, count) in counts.iter().enumerate() {
                let done = count.saturating_sub(start).min(there);
                let (scaled, scores) = (&scaled[query * size..(query + 1) * size], &mut scores[query][start - first..]);
                let fours = done / 4 * 4;
                for at in (0..fours).step_by(4) {
                    scores[at..at + 4].copy_from_slice(&dot_four_keys(scaled, &unpacked[at * size..(at + 4) * size]));
                }
                for at in fours..done {
                    scores[at] = dot_key(scaled, &unpacked[at * size..(at + 1) * size]);
                }
            }
        }
        for (query, _) in counts.iter().enumerate().filter(|(_, count)| **count > first) {
            let (own, scores) = (&mut own[query], &mut scores[query]);
            let mut largest = own.largest;
            for score in scores.iter() {
                if *score > largest {
                    largest = *score;
                }
            }
            let keep = exp(own.largest - largest);
            for scores in scores.chunks_exact_mut(16) {
                exp_lanes(Wide::from_slice(scores) - Wide::splat(largest)).copy_to_slice(scores);
            }
            own.sum = own.sum.mul_add(keep, sum_of_lanes(Wide::from_slice(&scores[..16]) + Wide::from_slice(&scores[16..])));
            own.largest = largest;
            keeps[query] = keep;
        }
        for start in (first..end).step_by(TURN) {
            let there = (end - start).min(TURN);
            unpack_halves(&mut unpacked[..there * size], &values[start * words..(start + there) * words]);
            for (query, count) in counts.iter().enumerate().filter(|(_, count)| **count > start) {
                let done = (count - start).min(there);
                let keep = if start == first { keeps[query] } else { 1.0 };
                add_values(&mut parts[query * size..(query + 1) * size], keep, &scores[query][start - first..][..done], &unpacked[..done * size]);
            }
        }
        for (query, count) in counts.iter().enumerate().filter(|(_, count)| **count > first) {
            if (first + TILE) % CHUNK == 0 || first + TILE >= *count {
                let row = query * size..(query + 1) * size;
                join_chunk(&mut to[row.clone()], &mut all[query], &mut parts[row], &mut own[query]);
            }
        }
    }
    for (to, all) in to.chunks_exact_mut(size).zip(&all) {
        scale_all(to, 1.0 / all.sum);
    }
}

/// Adds a chunk's result to that of the chunks before it, and clears it for the next one.
fn join_chunk(to: &mut [f32], all: &mut Score, part: &mut [f32], own: &mut Score) {
    if all.sum == 0.0 {
        *all = *own;
        to.copy_from_slice(part);
    } else if own.sum != 0.0 {
        let both = if own.largest > all.largest { own.largest } else { all.largest };
        let (keep, weight) = (exp(all.largest - both), exp(own.largest - both));
        for (to, part) in to.iter_mut().zip(part.iter()) {
            *to = part.mul_add(weight, *to * keep);
        }
        all.sum = all.sum.mul_add(keep, own.sum * weight);
        all.largest = both;
    }
    part.fill(0.0);
    *own = NO_SCORE;
}

pub fn scale_all(x: &mut [f32], factor: f32) {
    for x in x.iter_mut() {
        *x *= factor;
    }
}

/// The turns of a position: the cosine and sine for each pair of dimensions.
pub fn turns(position: usize, dimensions: usize, base: f32) -> Vec<(f32, f32)> {
    let factor = (base as f64).powf(-2.0 / dimensions as f64) as f32;
    let mut angle = position as f32;
    let mut all = Vec::new();
    for _ in 0..dimensions / 2 {
        all.push(turn_of(angle));
        angle *= factor;
    }
    all
}

/// Turns pairs of numbers that are half the turned dimensions apart, and leaves the rest.
pub fn turn(x: &mut [f32], turns: &[(f32, f32)]) {
    let half = turns.len();
    for (index, (cosine, sine)) in turns.iter().enumerate() {
        let (a, b) = (x[index], x[index + half]);
        x[index] = a.mul_add(*cosine, -(b * sine));
        x[index + half] = a.mul_add(*sine, b * cosine);
    }
}

/// `to = silu(gate) * x`, all of them as bits.
pub fn silu_times_bits(to: &mut [u32], gate: &[u32], x: &[u32]) {
    for ((to, gate), x) in to.chunks_exact_mut(16).zip(gate.chunks_exact(16)).zip(x.chunks_exact(16)) {
        let (gate, x) = (floats_of_16(Simd::from_slice(gate)), floats_of_16(Simd::from_slice(x)));
        bits_of_16(silu_lanes(gate) * x).copy_to_slice(to);
    }
}
