//! Bounded recent descriptors, never written to disk or fed back into selection.
use super::{Affinity, Appearance, Candidate, MatchEvidence, RecoveryConfig};
use std::collections::VecDeque;

const CAPACITY: usize = 6;

#[derive(Default)]
pub(super) struct AppearanceMemory(VecDeque<Appearance>);

#[derive(Clone, Copy)]
pub(super) struct Evidence {
    pub score: f32,
    pub detail: MatchEvidence,
}

fn similarity(a: Affinity, person: bool) -> Option<f32> {
    if person { a.embedding } else { Some(a.score) }
}

impl AppearanceMemory {
    pub fn remember(
        &mut self,
        candidate: &Candidate,
        evidence: MatchEvidence,
        config: RecoveryConfig,
    ) {
        let person = candidate.detection.class_id == 0;
        let strong = if person {
            config.minimum_person_similarity.max(0.82)
        } else {
            config.minimum_recovery_similarity.max(0.83)
        };
        if evidence.confidence < 0.65
            || evidence.anchor_similarity < strong
            || evidence.weak
            || evidence.memory_used
        {
            return;
        }
        // Repeated views must not crowd out other trusted poses.
        if self.0.iter().any(|old| {
            similarity(old.compare(&candidate.appearance), person).is_some_and(|s| s > 0.975)
        }) {
            return;
        }
        if self.0.len() == CAPACITY {
            self.0.pop_front();
        }
        self.0.push_back(candidate.appearance.clone());
    }

    pub fn assess(
        &self,
        anchor: &Appearance,
        candidate: &Candidate,
        config: RecoveryConfig,
        recovering: bool,
        wide: bool,
    ) -> Option<Evidence> {
        let person = candidate.detection.class_id == 0;
        let confidence = candidate.detection.confidence;
        let weak = confidence < config.minimum_detection_confidence;
        let original = anchor.compare(&candidate.appearance);
        let anchor_similarity = similarity(original, person)?;
        let mut person_min = config.minimum_person_similarity;
        let mut object_min = config.minimum_recovery_similarity;
        if wide {
            person_min = person_min.max(config.minimum_wide_person_similarity);
        }
        if weak {
            // Low detector confidence needs strong *original* appearance.
            // Two weak observations never restore a track.
            person_min = person_min.max(0.84);
            object_min = object_min.max(0.86);
        }
        let direct = original.accepted(recovering, person, object_min, person_min);
        let memory_similarity = self
            .0
            .iter()
            .map(|reference| reference.compare(&candidate.appearance))
            .filter(|aff| aff.accepted(true, person, object_min.max(0.82), person_min.max(0.80)))
            .filter_map(|aff| similarity(aff, person))
            .max_by(f32::total_cmp);
        let score = if direct {
            anchor_similarity
        } else {
            // Strong independent evidence from the original click remains
            // mandatory. No chaining from a recovered or tentative appearance.
            if weak || wide || !recovering && !person {
                return None;
            }
            if person {
                if anchor_similarity < (person_min - 0.12).max(0.60) {
                    return None;
                }
            } else if anchor_similarity < (object_min - 0.08).max(0.70)
                || original.color < 0.68
                || original.spatial < 0.65
                || original.texture < 0.30
                || original.gradient < 0.4
                || !original.textured
            {
                return None;
            }
            let corroborated = 0.4 * anchor_similarity + 0.6 * memory_similarity?;
            if corroborated < (if person { person_min } else { object_min }) {
                return None;
            }
            corroborated
        };
        Some(Evidence {
            score,
            detail: MatchEvidence {
                confidence,
                weak,
                anchor_similarity,
                memory_similarity,
                memory_used: !direct,
            },
        })
    }
}
