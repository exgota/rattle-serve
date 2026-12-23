//! `expf`, `logf`, `sinf` and `cosf` as glibc 2.39 has them on a CPU with fused products, bit for bit: the reference calls
//! those. They are the ones of Arm's optimized routines (MIT license). `devbox/libm_check.cpp` and `devbox/turn_check.cpp`
//! compare the same steps in C++ with the installed library, for every float.

const POWERS: [u64; 32] = [
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51, 0x3fef72b83c7d517b,
    0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1, 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb,
    0x3feedea64c123422, 0x3feece086061892d, 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429,
    0x3feea47eb03a5585, 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d, 0x3feee89f995ad3ad,
    0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
];

/// `x` isn't a NaN.
pub fn exp(x: f32) -> f32 {
    if x > 88.72283172607422 {
        return f32::INFINITY;
    }
    if x < -103.97207641601562 {
        return 0.0;
    }
    let x = x as f64;
    let steps = f64::from_bits(0x40471547652b82fe);
    let shift = f64::from_bits(0x4338000000000000);
    let turned = steps.mul_add(x, shift);
    let whole = turned.to_bits();
    let rest = steps.mul_add(x, -(turned - shift));
    let power = f64::from_bits(POWERS[(whole % 32) as usize].wrapping_add(whole << 47));
    let high = f64::from_bits(0x3ebc6af84b912394).mul_add(rest, f64::from_bits(0x3f2ebfce50fac4f3));
    let low = f64::from_bits(0x3f962e42ff0c52d6).mul_add(rest, 1.0);
    (high.mul_add(rest * rest, low) * power) as f32
}

/// Each 16th's inverse and logarithm.
const LOGARITHMS: [(u64, u64); 16] = [
    (0x3ff661ec79f8f3be, 0xbfd57bf7808caade), (0x3ff571ed4aaf883d, 0xbfd2bef0a7c06ddb),
    (0x3ff49539f0f010b0, 0xbfd01eae7f513a67), (0x3ff3c995b0b80385, 0xbfcb31d8a68224e9),
    (0x3ff30d190c8864a5, 0xbfc6574f0ac07758), (0x3ff25e227b0b8ea0, 0xbfc1aa2bc79c8100),
    (0x3ff1bb4a4a1a343f, 0xbfba4e76ce8c0e5e), (0x3ff12358f08ae5ba, 0xbfb1973c5a611ccc),
    (0x3ff0953f419900a7, 0xbfa252f438e10c1e), (0x3ff0000000000000, 0x0000000000000000),
    (0x3fee608cfd9a47ac, 0x3faaa5aa5df25984), (0x3feca4b31f026aa0, 0x3fbc5e53aa362eb4),
    (0x3feb2036576afce6, 0x3fc526e57720db08), (0x3fe9c2d163a1aa2d, 0x3fcbc2860d224770),
    (0x3fe886e6037841ed, 0x3fd1058bc8a07ee1), (0x3fe767dcf5534862, 0x3fd4043057b6ee09),
];

/// The natural logarithm of a normal float above zero.
pub fn ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let moved = bits.wrapping_sub(0x3f33_0000);
    let (inverse, logarithm) = LOGARITHMS[(moved >> 19 & 15) as usize];
    let exponent = (moved as i32 >> 23) as f64;
    let part = f32::from_bits(bits.wrapping_sub(moved & 0xff80_0000)) as f64;
    let rest = part.mul_add(f64::from_bits(inverse), -1.0);
    let base = exponent.mul_add(f64::from_bits(0x3fe62e42fefa39ef), f64::from_bits(logarithm));
    let square = rest * rest;
    let sum = f64::from_bits(0x3fd5575b0be00b6a).mul_add(rest, f64::from_bits(0xbfdffffef20a4123));
    let sum = f64::from_bits(0xbfd00ea348b88334).mul_add(square, sum);
    sum.mul_add(square, base + rest) as f32
}

/// The bits of 4 / pi, 32 from each eighth on
const INVERSE_PI: [u32; 24] = [
    0xa2, 0xa2f9, 0xa2f983, 0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529,
    0x441529fc, 0x1529fc27, 0x29fc2757, 0xfc2757d1, 0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0,
    0x34ddc0db, 0xddc0db62, 0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041,
];

/// The cosine and the sine of a finite float of at least zero.
pub fn turn_of(angle: f32) -> (f32, f32) {
    let bits = angle.to_bits();
    let top = bits >> 20;
    if top < 0x398 {
        return (1.0, angle);
    }
    let mut x = angle as f64;
    let mut quarters = 0u64;
    if top >= 0x3f4 {
        if top < 0x42f {
            let turned = (x * f64::from_bits(0x41645f306dc9c883)) as i64;
            let count = turned + 0x80_0000 >> 24;
            x = (-(count as f64)).mul_add(f64::from_bits(0x3ff921fb54442d18), x);
            quarters = count as u64;
        } else {
            let place = (bits >> 26 & 15) as usize;
            let digits = (bits & 0xff_ffff | 0x80_0000) << (bits >> 23 & 7);
            let high = digits.wrapping_mul(INVERSE_PI[place]) as u64;
            let middle = digits as u64 * INVERSE_PI[place + 4] as u64;
            let low = digits as u64 * INVERSE_PI[place + 8] as u64;
            let product = (low >> 32 | high << 32).wrapping_add(middle);
            quarters = product.wrapping_add(1 << 61) >> 62;
            x = product.wrapping_sub(quarters << 62) as i64 as f64 * f64::from_bits(0x3c1921fb54442d18);
        }
    }
    let square = x * x;
    let fourth = square * square;
    let cube = x * square;
    let sine = square.mul_add(f64::from_bits(0xbf2994eb3774cf24), f64::from_bits(0x3f81107605230bc4));
    let sine = (cube * square).mul_add(sine, cube.mul_add(f64::from_bits(0xbfc555545995a603), x)) as f32;
    let cosine = square.mul_add(f64::from_bits(0x3ef99343027bf8c3), f64::from_bits(0xbf56c087e89a359d));
    let start = fourth.mul_add(f64::from_bits(0x3fa55553e1068f19), square.mul_add(f64::from_bits(0xbfdffffffd0c621c), 1.0));
    let cosine = (fourth * square).mul_add(cosine, start) as f32;
    match quarters % 4 {
        0 => (cosine, sine),
        1 => (-sine, cosine),
        2 => (-cosine, -sine),
        _ => (sine, -cosine),
    }
}
