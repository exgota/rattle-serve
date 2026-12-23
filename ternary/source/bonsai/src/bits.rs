//! Vectors of floats as their bits, and back. `Simd` has no method for this in Rattle, so these go a lane at a time.

use std::simd::Simd;

macro_rules! same_bits {
    ($($name:ident $N:literal $From:ident => $To:ident $lane:path;)*) => {$(
        #[inline(always)]
        pub fn $name(x: Simd<$From, $N>) -> Simd<$To, $N> {
            let from = x.to_array();
            let mut to = [<$To>::default(); $N];
            for lane in 0..$N {
                to[lane] = $lane(from[lane]);
            }
            Simd::from_array(to)
        }
    )*};
}

same_bits! {
    bits_of_8 8 f32 => u32 f32::to_bits;
    floats_of_8 8 u32 => f32 f32::from_bits;
    bits_of_16 16 f32 => u32 f32::to_bits;
    floats_of_16 16 u32 => f32 f32::from_bits;
    bits_of_32 32 f32 => u32 f32::to_bits;
    floats_of_32 32 u32 => f32 f32::from_bits;
    reals_of_8 8 u64 => f64 f64::from_bits;
}
