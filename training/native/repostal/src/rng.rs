//! SplitMix64 with simple draws (`below` = next % n, `unit` = top 53 bits), seeded from a
//! pair (seed, stream): the stream is a line id for noise and a shard number for shuffling,
//! so a result does not depend on the batch, worker or thread that produces it.

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

pub struct SplitMix(u64);

impl SplitMix {
    pub fn new(seed: u64, stream: u64) -> Self {
        SplitMix(seed.wrapping_mul(GOLDEN) ^ stream)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(GOLDEN);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in 0..n.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// A number in [0, 1).
    #[inline]
    pub(crate) fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// A number in a..=b.
    pub(crate) fn randint(&mut self, a: usize, b: usize) -> usize {
        a + self.below(b - a + 1)
    }

    /// `k` different elements of `seq`, in random order.
    pub(crate) fn sample<T: Copy>(&mut self, seq: &[T], k: usize) -> Vec<T> {
        let mut pool = seq.to_vec();
        for j in 0..k {
            let r = j + self.below(pool.len() - j);
            pool.swap(j, r);
        }
        pool.truncate(k);
        pool
    }
}
