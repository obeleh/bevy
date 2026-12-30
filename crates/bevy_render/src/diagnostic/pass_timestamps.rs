//! Pass boundary timestamps also work on adapters without in-encoder timestamps.

use super::internal::MAX_TIMESTAMP_QUERIES;

/// Results of one frame's pass timestamp capture, in encoding order.
/// Multiple passes can have the same label. Different passes can overlap.
#[derive(Debug, Default)]
pub struct GpuPassTimings {
    /// Whether the device exposes timestamp queries.
    pub supported: bool,
    /// Passes with a valid pair of timestamps.
    pub passes: Vec<GpuPassTiming>,
    /// Labels of passes for which no query pair was available.
    pub skipped: Vec<String>,
    /// Labels of passes with invalid or unavailable GPU timestamps.
    pub invalid: Vec<String>,
}

/// One interval on the GPU clock. It has no shared origin with CPU timestamps.
#[derive(Debug)]
pub struct GpuPassTiming {
    /// Label supplied by the pass descriptor.
    pub label: String,
    /// Milliseconds since the first valid GPU timestamp in this frame.
    pub start_ms: f64,
    /// Elapsed milliseconds between the start and end of the pass.
    pub duration_ms: f64,
}

pub(super) struct PassCapture {
    labels: Vec<(u32, String)>,
    skipped: Vec<String>,
    callback: Box<dyn FnOnce(GpuPassTimings) + Send + Sync>,
}

impl PassCapture {
    pub fn new(callback: impl FnOnce(GpuPassTimings) + Send + Sync + 'static) -> Self {
        Self {
            labels: Vec::new(),
            skipped: Vec::new(),
            callback: Box::new(callback),
        }
    }

    /// The caller holds the frame lock while reserving both indices. Never take
    /// either half of a pair if the pass already owns the descriptor's writes.
    pub fn reserve(&mut self, next: &mut u32, label: Option<&str>, occupied: bool) -> Option<u32> {
        let label = label.unwrap_or("unlabeled").to_owned();
        if occupied || *next > MAX_TIMESTAMP_QUERIES - 2 {
            self.skipped.push(label);
            return None;
        }
        let first = *next;
        *next += 2;
        self.labels.push((first, label));
        Some(first)
    }

    pub fn finish(self, timestamps: Option<&[u64]>, previous: &[u64], period_ns: f32) {
        let Some(timestamps) = timestamps else {
            (self.callback)(GpuPassTimings::default());
            return;
        };
        let mut result = GpuPassTimings {
            supported: true,
            skipped: self.skipped,
            ..Default::default()
        };
        let interval = |index: u32| {
            let begin = *timestamps.get(index as usize)?;
            let end = *timestamps.get(index as usize + 1)?;
            // Empty Metal passes can leave the counter slots untouched or
            // report MTLCounterErrorValue. Check the same recycled query set,
            // not the last frame to finish (which can arrive out of order).
            (previous.get(index as usize) != Some(&begin)
                && previous.get(index as usize + 1) != Some(&end)
                && begin != 0
                && end != u64::MAX
                && end > begin
                && period_ns.is_finite()
                && period_ns > 0.0)
                .then_some((begin, end))
        };
        let origin = self
            .labels
            .iter()
            .filter_map(|(i, _)| interval(*i))
            .map(|(begin, _)| begin)
            .min()
            .unwrap_or(0);
        let ms_per_tick = f64::from(period_ns) / 1e6;
        for (index, label) in self.labels {
            if let Some((begin, end)) = interval(index) {
                result.passes.push(GpuPassTiming {
                    label,
                    start_ms: (begin - origin) as f64 * ms_per_tick,
                    duration_ms: (end - begin) as f64 * ms_per_tick,
                });
            } else {
                result.invalid.push(label);
            }
        }
        (self.callback)(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn reservations_do_not_replace_caller_queries_or_split_the_last_pair() {
        let (tx, rx) = mpsc::channel();
        let mut capture = PassCapture::new(move |data| tx.send(data).unwrap());
        let mut next = MAX_TIMESTAMP_QUERIES - 3;
        assert_eq!(capture.reserve(&mut next, None, true), None);
        assert_eq!(
            capture.reserve(&mut next, None, false),
            Some(MAX_TIMESTAMP_QUERIES - 3)
        );
        assert_eq!(capture.reserve(&mut next, None, false), None);
        assert_eq!(next, MAX_TIMESTAMP_QUERIES - 1);
        capture.finish(Some(&[]), &[], 1.0);
        let result = rx.recv().unwrap();
        assert_eq!((result.skipped.len(), result.invalid.len()), (2, 1));
    }

    #[test]
    fn stale_slots_do_not_move_the_gpu_clock_origin() {
        let (tx, rx) = mpsc::channel();
        let mut capture = PassCapture::new(move |data| tx.send(data).unwrap());
        let mut next = 0;
        for label in ["empty", "partial", "draw"] {
            capture.reserve(&mut next, Some(label), false).unwrap();
        }
        capture.finish(Some(&[5, 6, 8, 200, 190, 210]), &[5, 6, 8, 9], 1.0);
        let result = rx.recv().unwrap();
        assert_eq!(result.invalid, ["empty", "partial"]);
        assert_eq!(result.passes.len(), 1);
        assert_eq!(result.passes[0].start_ms, 0.);
    }

    #[test]
    fn repeated_passes_use_gpu_order_and_reject_invalid_pairs() {
        let (tx, rx) = mpsc::channel();
        let mut capture = PassCapture::new(move |data| tx.send(data).unwrap());
        let mut next = 0;
        for _ in 0..6 {
            capture.reserve(&mut next, Some("shadow"), false).unwrap();
        }
        let t = 1u64 << 60;
        capture.finish(
            Some(&[t + 20, t + 21, t, t + 30, 0, t, t, t, t, u64::MAX, t, 3]),
            &[],
            2.0,
        );
        let result = rx.recv().unwrap();
        assert!(result.supported);
        assert_eq!(result.invalid.len(), 4);
        assert_eq!(result.passes.len(), 2);
        assert_eq!(result.passes[0].duration_ms, 0.000002);
        assert_eq!(result.passes[1].start_ms, 0.0);
        assert!(result.passes[0].start_ms > 0.0);
    }
}
