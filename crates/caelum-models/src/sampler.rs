//! Autoregressive token sampler: Greedy, Temperature, Top-K, Top-P (Nucleus), Min-P,
//! Repetition / Frequency / Presence penalties, and per-token logit bias.

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Minimum probability relative to the most likely token (0.0 = disabled).
    pub min_p: f32,
    pub repetition_penalty: f32,
    /// How many recent tokens the repetition / frequency / presence penalties inspect.
    /// `0` disables the window entirely.
    pub repeat_last_n: usize,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// Additive bias applied to logits before sampling, as `(token_id, bias)`.
    pub logit_bias: Vec<(u32, f32)>,
    /// Enable prompt-lookup speculative decoding when greedy (temperature == 0).
    /// On by default; it is a no-op for non-greedy sampling and unsupported models.
    pub speculative: bool,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repetition_penalty: 1.1,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            logit_bias: Vec::new(),
            speculative: true,
            seed: 42,
        }
    }
}

/// Deterministic Xoshiro256** PRNG (zero external dependencies).
struct Rng {
    s: [u64; 4],
}

impl Rng {
    fn from_seed(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut s = [0u64; 4];
        for slot in &mut s {
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = x ^ (x >> 31);
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        }
        Self { s }
    }

    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng: Rng,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let rng = Rng::from_seed(cfg.seed);
        Self { cfg, rng }
    }

    /// Applies `logit_bias` plus repetition / frequency / presence penalties in place.
    /// This is the whole pre-sampling transform, shared by `sample` and `greedy_token`.
    fn apply_penalties(&self, logits: &mut [f32], history: &[u32]) {
        // 1. Per-token logit bias (OpenAI `logit_bias`), clamped to the documented range.
        if !self.cfg.logit_bias.is_empty() {
            for &(tok, bias) in &self.cfg.logit_bias {
                let idx = tok as usize;
                if idx < logits.len() && logits[idx].is_finite() {
                    logits[idx] += bias.clamp(-100.0, 100.0);
                }
            }
        }

        // 2. Repetition / frequency / presence penalties over the recent window.
        let window_start = if self.cfg.repeat_last_n == 0 {
            history.len()
        } else {
            history.len().saturating_sub(self.cfg.repeat_last_n)
        };
        let window = &history[window_start..];
        if !window.is_empty() {
            // Count occurrences per token in the window (deduplicated for repetition penalty).
            let mut counts: Vec<(usize, u32)> = Vec::new();
            for &tok in window {
                let idx = tok as usize;
                if idx >= logits.len() {
                    continue;
                }
                if let Some(entry) = counts.iter_mut().find(|(t, _)| *t == idx) {
                    entry.1 += 1;
                } else {
                    counts.push((idx, 1));
                }
            }

            if (self.cfg.repetition_penalty - 1.0).abs() > 1e-6 {
                for &(idx, _) in &counts {
                    if logits[idx].is_finite() {
                        if logits[idx] > 0.0 {
                            logits[idx] /= self.cfg.repetition_penalty;
                        } else {
                            logits[idx] *= self.cfg.repetition_penalty;
                        }
                    }
                }
            }

            if self.cfg.frequency_penalty != 0.0 || self.cfg.presence_penalty != 0.0 {
                for &(idx, count) in &counts {
                    if !logits[idx].is_finite() {
                        continue;
                    }
                    logits[idx] -= self.cfg.frequency_penalty * count as f32;
                    logits[idx] -= self.cfg.presence_penalty;
                }
            }
        }
    }

    /// Greedy (temperature 0) selection including bias and penalties.
    ///
    /// Speculative decoding compares draft tokens against this so that it stays
    /// bit-identical to the plain greedy path even when penalties are enabled.
    pub fn greedy_token(&self, logits: &mut [f32], history: &[u32]) -> u32 {
        self.apply_penalties(logits, history);
        argmax_token(logits)
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        self.apply_penalties(logits, history);

        // 3. Greedy decoding
        if self.cfg.temperature <= 0.0 {
            return argmax_token(logits);
        }

        // 4. Temperature + Top-K
        let inv_temp = 1.0 / self.cfg.temperature;
        let mut candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, &v)| v.is_finite())
            .map(|(i, &v)| (i, v * inv_temp))
            .collect();

        if candidates.is_empty() {
            return 0;
        }

        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        if self.cfg.top_k > 0 && candidates.len() > self.cfg.top_k {
            candidates.truncate(self.cfg.top_k);
        }

        let max_logit = candidates[0].1;
        let mut probs: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        let mut sum = 0.0f32;
        for (id, val) in candidates {
            let p = (val - max_logit).exp();
            sum += p;
            probs.push((id, p));
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }

        // 5. Min-P cutoff (relative to the most likely token), then renormalize.
        if self.cfg.min_p > 0.0 {
            let threshold = probs[0].1 * self.cfg.min_p.clamp(0.0, 1.0);
            probs.retain(|&(_, p)| p >= threshold);
            if probs.is_empty() {
                probs.push((0, 1.0));
            }
            let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }

        // 6. Nucleus Top-P cutoff
        if self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= self.cfg.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }

        let r = self.rng.next_f32();
        let mut cdf = 0.0f32;
        for &(id, p) in &probs {
            cdf += p;
            if r <= cdf {
                return id as u32;
            }
        }
        probs.last().map(|&(id, _)| id as u32).unwrap_or(0)
    }
}

/// Index of the largest logit (ties resolve to the lowest token id).
pub fn argmax_token(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    best_id as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn greedy() -> SamplerConfig {
        SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 1.0,
            repeat_last_n: 0,
            ..Default::default()
        }
    }

    #[test]
    fn test_min_p_keeps_only_top_token() {
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.5,
            repetition_penalty: 1.0,
            repeat_last_n: 0,
            ..Default::default()
        };
        let mut sampler = Sampler::new(cfg);
        for _ in 0..32 {
            let mut logits = vec![10.0f32, 0.0, 0.0];
            assert_eq!(sampler.sample(&mut logits, &[]), 0);
        }
    }

    #[test]
    fn test_repeat_last_n_zero_disables_penalty() {
        let mut cfg = greedy();
        cfg.repetition_penalty = 4.0;
        cfg.repeat_last_n = 0;
        let mut sampler = Sampler::new(cfg.clone());
        let mut logits = vec![1.0f32, 0.5];
        assert_eq!(sampler.sample(&mut logits, &[0, 0, 0]), 0);

        cfg.repeat_last_n = 64;
        let mut sampler = Sampler::new(cfg);
        let mut logits = vec![1.0f32, 0.5];
        assert_eq!(sampler.sample(&mut logits, &[0, 0, 0]), 1);
    }

    #[test]
    fn test_frequency_vs_presence_penalty_counts() {
        // Frequency penalty scales with count (3 occurrences -> -1.5).
        let mut cfg = greedy();
        cfg.frequency_penalty = 0.5;
        cfg.repeat_last_n = 64;
        let mut sampler = Sampler::new(cfg);
        let mut logits = vec![0.0f32, 0.0];
        let _ = sampler.sample(&mut logits, &[0, 0, 0]);
        assert!((logits[0] - (-1.5)).abs() < 1e-6, "freq logit = {}", logits[0]);

        // Presence penalty is applied once regardless of count.
        let mut cfg = greedy();
        cfg.presence_penalty = 0.5;
        cfg.repeat_last_n = 64;
        let mut sampler = Sampler::new(cfg);
        let mut logits = vec![0.0f32, 0.0];
        let _ = sampler.sample(&mut logits, &[0, 0, 0]);
        assert!((logits[0] - (-0.5)).abs() < 1e-6, "presence logit = {}", logits[0]);
    }

    #[test]
    fn test_logit_bias_can_force_or_forbid_token() {
        let mut cfg = greedy();
        cfg.logit_bias = vec![(1, 5.0)];
        let mut sampler = Sampler::new(cfg);
        let mut logits = vec![0.0f32, 0.0];
        assert_eq!(sampler.sample(&mut logits, &[]), 1);

        let mut cfg = greedy();
        cfg.logit_bias = vec![(0, 5.0), (1, -100.0)];
        let mut sampler = Sampler::new(cfg);
        let mut logits = vec![0.0f32, 0.0];
        assert_eq!(sampler.sample(&mut logits, &[]), 0);
    }

    #[test]
    fn test_greedy_token_applies_penalties() {
        let mut cfg = greedy();
        cfg.repetition_penalty = 4.0;
        cfg.repeat_last_n = 64;
        let sampler = Sampler::new(cfg);
        let mut logits = vec![1.0f32, 0.5];
        assert_eq!(sampler.greedy_token(&mut logits, &[0, 0, 0]), 1);
    }

    #[test]
    fn test_seed_is_reproducible() {
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            repeat_last_n: 0,
            seed: 7,
            ..Default::default()
        };
        let mut a = Sampler::new(cfg.clone());
        let mut b = Sampler::new(cfg);
        for _ in 0..64 {
            let mut la = vec![0.0f32; 4];
            let mut lb = vec![0.0f32; 4];
            assert_eq!(a.sample(&mut la, &[]), b.sample(&mut lb, &[]));
        }
    }
}
