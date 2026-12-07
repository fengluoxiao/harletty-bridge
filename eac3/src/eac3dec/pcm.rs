// SPDX-License-Identifier: Apache-2.0

use super::joc::{JocObjectDecoderState, JocObjectMatrices};
use super::metadata::{JocPayload, MetadataParseState, OamdPayload, ParsedEmdfPayloadData};
use super::syncframe::{
    AccessUnitInfo, AuxDataDecodeState, CoreDecodeState, ParseError,
    decode_core_pcm_frame_with_state, inspect_access_unit_with_metadata_state,
    inspect_legacy_ac3_access_unit,
};
use crate::BedChannel;

#[derive(Debug, Clone, PartialEq)]
/// Decoded core channel PCM for one access unit.
pub struct CorePcmFrame {
    pub sample_rate: u32,
    pub fullband_channel_order: Vec<BedChannel>,
    pub fullband_channels: Vec<Vec<f32>>,
    pub lfe_channel: Option<Vec<f32>>,
}

impl CorePcmFrame {
    /// Number of samples carried by each channel in this frame.
    pub fn samples_per_channel(&self) -> usize {
        self.fullband_channels
            .first()
            .map(|channel| channel.len())
            .or_else(|| self.lfe_channel.as_ref().map(Vec::len))
            .unwrap_or(0)
    }

    /// Total channel count including the optional LFE channel.
    pub fn total_channels(&self) -> usize {
        self.fullband_channels.len() + usize::from(self.lfe_channel.is_some())
    }
}

/// Speaker positions a dependent-substream `chanmap` carries, in coded-channel
/// order (MSB→LSB; pair bits emit left then right). Only the bits that map to a
/// concrete bed position are emitted — enough for the common 5.1/7.1 channel
/// extensions (e.g. 0x1A00 = Ls, Rs, Lrs/Rrs).
pub fn dependent_chanmap_positions(chanmap: u16) -> Vec<BedChannel> {
    use BedChannel::*;
    const TABLE: &[(u16, &[BedChannel])] = &[
        (1 << 15, &[FrontLeft]),
        (1 << 14, &[Center]),
        (1 << 13, &[FrontRight]),
        (1 << 12, &[SurroundLeft]),
        (1 << 11, &[SurroundRight]),
        (1 << 9, &[RearLeft, RearRight]), // Lrs/Rrs (back surrounds)
        (1 << 8, &[RearCenter]),          // Cs
        (1 << 5, &[WideLeft, WideRight]), // Lw/Rw
    ];
    let mut out = Vec::new();
    for &(bit, chans) in TABLE {
        if chanmap & bit != 0 {
            out.extend_from_slice(chans);
        }
    }
    out
}

/// Merge a decoded core (5.1) with its dependent E-AC-3 substream — the discrete
/// surround/back channels of a 7.1 extension — into one bed, placing the
/// dependent's channels by its `chanmap`. Returns `None` (caller falls back to
/// the core alone) when the dependent can't be decoded or doesn't line up.
pub fn merge_core_with_dependent(
    dependent_decoder: &mut PcmDecoder,
    core: &CorePcmFrame,
    dependent_frame: &[u8],
) -> Option<CorePcmFrame> {
    let dep = dependent_decoder.push_access_unit(dependent_frame).ok()?;
    let positions = dependent_chanmap_positions(dep.info.dependent_channel_map?);
    let dep_pcm = dep.pcm;
    if positions.len() != dep_pcm.fullband_channels.len()
        || dep_pcm.samples_per_channel() != core.samples_per_channel()
    {
        return None;
    }

    // Start from the core's fullband channels, then overlay the dependent's:
    // replace a position the core also carried (discrete side surrounds) or
    // append a new one (the back pair).
    let mut order: Vec<BedChannel> = core.fullband_channel_order.clone();
    let mut chans: Vec<Vec<f32>> = core.fullband_channels.clone();
    for (i, &pos) in positions.iter().enumerate() {
        match order.iter().position(|&b| b == pos) {
            Some(idx) => chans[idx] = dep_pcm.fullband_channels[i].clone(),
            None => {
                order.push(pos);
                chans.push(dep_pcm.fullband_channels[i].clone());
            }
        }
    }

    Some(CorePcmFrame {
        sample_rate: core.sample_rate,
        fullband_channel_order: order,
        fullband_channels: chans,
        lfe_channel: core.lfe_channel.clone(),
    })
}

#[derive(Debug, Clone, PartialEq)]
/// Object-audio PCM plus the metadata that was active for the same access unit.
///
/// `object_channels` contains every decoded JOC essence slot in stable
/// bitstream order. Except for the ordinary LFE channel carried independently
/// by [`CorePcmFrame`], a slot may represent a non-LFE bed member, LFE2, ISF,
/// or a dynamic object. Mapping those slots to OAMD objects is an upper-layer
/// presentation concern.
pub struct ObjectPcmFrame {
    pub core: CorePcmFrame,
    pub object_channels: Vec<Vec<f32>>,
    pub object_active: Vec<bool>,
    pub joc: JocPayload,
    pub oamd_payloads: Vec<(OamdPayload, Option<u16>)>,
}

impl ObjectPcmFrame {
    /// Sample delay shared by object PCM, companion core/LFE, and OAMD events.
    /// Callers must use this per-frame value rather than the base QMF constant.
    pub fn processing_latency_samples(&self) -> usize {
        super::joc::processing_latency_samples(&self.core, &self.joc)
    }

    /// Number of samples carried by each decoded channel in this frame.
    pub fn samples_per_channel(&self) -> usize {
        self.core.samples_per_channel()
    }

    /// Number of stable JOC output slots decoded for this frame.
    pub fn object_count(&self) -> usize {
        self.object_channels.len()
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Result returned by [`PcmDecoder::push_access_unit`].
pub struct PcmPushResult {
    pub frames_seen: u64,
    pub info: AccessUnitInfo,
    pub pcm: CorePcmFrame,
}

#[derive(Debug, Clone, PartialEq)]
/// Result returned by [`ObjectPcmDecoder::push_access_unit`] when the frame contains object data.
pub struct ObjectPcmPushResult {
    pub frames_seen: u64,
    pub info: AccessUnitInfo,
    pub pcm: ObjectPcmFrame,
}

#[derive(Debug)]
/// Stateful decoder for the core channel PCM path.
///
/// This decoder keeps both bitstream syntax state and cross-frame metadata state, so callers must
/// preserve frame order and call [`PcmDecoder::reset`] after discontinuities.
pub struct PcmDecoder {
    frames_seen: u64,
    aux_state: AuxDataDecodeState,
    core_state: CoreDecodeState,
    metadata_state: MetadataParseState,
    debug_log_level: log::Level,
}

impl Default for PcmDecoder {
    fn default() -> Self {
        Self {
            frames_seen: 0,
            aux_state: AuxDataDecodeState::default(),
            core_state: CoreDecodeState::default(),
            metadata_state: MetadataParseState::default(),
            debug_log_level: log::Level::Debug,
        }
    }
}

impl PcmDecoder {
    /// Create a fresh PCM decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset all cross-frame decode state.
    pub fn reset(&mut self) {
        self.frames_seen = 0;
        self.reset_decode_state();
    }

    /// Reset the cross-frame bitstream state (IMDCT overlap-add delay, block
    /// syntax, metadata sequencing) without touching `frames_seen`. A failed
    /// decode can leave this state partially mutated, so it must never be
    /// carried into the next frame.
    fn reset_decode_state(&mut self) {
        self.aux_state.reset();
        self.core_state.reset();
        self.metadata_state.reset();
    }

    /// Number of access units accepted since the last reset.
    pub fn frames_seen(&self) -> u64 {
        self.frames_seen
    }

    /// Whether the most recently decoded block had Spectral Extension
    /// active (`spxinu == 1`). Useful for picking content that exercises
    /// the SPX synthesis path.
    pub fn last_spx_in_use(&self) -> bool {
        self.core_state.spx_in_use_snapshot()
    }

    /// Per-channel SPX participation flags (`chinspx[ch]`) at the end of
    /// the most recently decoded block. Empty before the first frame.
    pub fn last_chinspx(&self) -> &[bool] {
        self.core_state.chinspx_snapshot()
    }

    /// Configure the metadata / aux diagnostic log level for this decoder instance.
    pub fn set_debug_log_level(&mut self, level: log::Level) {
        self.debug_log_level = level;
    }

    fn apply_debug_log_level(&self) {
        super::metadata::set_metadata_log_level(self.debug_log_level);
        super::syncframe::set_aux_log_level(self.debug_log_level);
    }

    /// Decode one complete access unit into core PCM.
    ///
    /// On `Err`, the decoder's cross-frame state is reset: a failed decode may
    /// have left it partially mutated, and reusing it would corrupt every
    /// following frame (stale IMDCT overlap-add delay, stale coupling state).
    pub fn push_access_unit(&mut self, access_unit: &[u8]) -> Result<PcmPushResult, ParseError> {
        self.push_access_unit_inner(access_unit).inspect_err(|_| {
            self.reset_decode_state();
        })
    }

    fn push_access_unit_inner(&mut self, access_unit: &[u8]) -> Result<PcmPushResult, ParseError> {
        self.apply_debug_log_level();
        let info = inspect_access_unit_with_metadata_state(
            access_unit,
            &mut self.metadata_state,
            Some(&mut self.aux_state),
        )?;

        if access_unit.len() < info.frame_size {
            return Err(ParseError::TruncatedFrame {
                expected: info.frame_size,
                available: access_unit.len(),
            });
        }
        if access_unit.len() != info.frame_size {
            return Err(ParseError::TrailingData {
                expected: info.frame_size,
                provided: access_unit.len(),
            });
        }

        let pcm = decode_core_pcm_frame_with_state(access_unit, &info, &mut self.core_state)?;
        self.frames_seen += 1;
        Ok(PcmPushResult {
            frames_seen: self.frames_seen,
            info,
            pcm,
        })
    }

    /// Decode one complete legacy AC-3 syncframe into core PCM.
    ///
    /// On `Err`, the decoder's cross-frame state is reset (see
    /// [`PcmDecoder::push_access_unit`]).
    pub fn push_legacy_ac3_access_unit(
        &mut self,
        access_unit: &[u8],
    ) -> Result<PcmPushResult, ParseError> {
        self.push_legacy_ac3_access_unit_inner(access_unit)
            .inspect_err(|_| {
                self.reset_decode_state();
            })
    }

    fn push_legacy_ac3_access_unit_inner(
        &mut self,
        access_unit: &[u8],
    ) -> Result<PcmPushResult, ParseError> {
        self.apply_debug_log_level();
        let info = inspect_legacy_ac3_access_unit(access_unit)?;

        if access_unit.len() < info.frame_size {
            return Err(ParseError::TruncatedFrame {
                expected: info.frame_size,
                available: access_unit.len(),
            });
        }
        if access_unit.len() != info.frame_size {
            return Err(ParseError::TrailingData {
                expected: info.frame_size,
                provided: access_unit.len(),
            });
        }

        let pcm = decode_core_pcm_frame_with_state(access_unit, &info, &mut self.core_state)?;
        self.frames_seen += 1;
        Ok(PcmPushResult {
            frames_seen: self.frames_seen,
            info,
            pcm,
        })
    }
}

#[derive(Debug)]
/// Stateful decoder for dynamic object PCM.
///
/// This is the highest-level decoder before rendering. It returns `Ok(None)` for frames that do
/// not carry the required dynamic-object payloads.
pub struct ObjectPcmDecoder {
    frames_seen: u64,
    aux_state: AuxDataDecodeState,
    core_state: CoreDecodeState,
    joc_state: JocObjectDecoderState,
    metadata_state: MetadataParseState,
    debug_log_level: log::Level,
}

impl Default for ObjectPcmDecoder {
    fn default() -> Self {
        Self {
            frames_seen: 0,
            aux_state: AuxDataDecodeState::default(),
            core_state: CoreDecodeState::default(),
            joc_state: JocObjectDecoderState::default(),
            metadata_state: MetadataParseState::default(),
            debug_log_level: log::Level::Debug,
        }
    }
}

impl ObjectPcmDecoder {
    /// Compare sparse coefficient prediction on the validated conditioned JOC
    /// path. Takes effect on future access units without resetting audio state.
    pub fn set_joc_sparse_predictor_restart(&mut self, enabled: bool) {
        self.joc_state.set_sparse_predictor_restart(enabled);
    }

    pub fn joc_sparse_predictor_restart(&self) -> bool {
        self.joc_state.sparse_predictor_restart()
    }

    /// Create a fresh object decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset all cross-frame decode state.
    pub fn reset(&mut self) {
        self.frames_seen = 0;
        self.reset_decode_state();
    }

    /// Reset the cross-frame bitstream state without touching `frames_seen`
    /// (see [`PcmDecoder`]'s private counterpart).
    fn reset_decode_state(&mut self) {
        self.aux_state.reset();
        self.core_state.reset();
        self.joc_state.reset();
        self.metadata_state.reset();
    }

    /// Number of access units accepted since the last reset.
    pub fn frames_seen(&self) -> u64 {
        self.frames_seen
    }

    /// Per-object subband matrices reconstructed for the most recent decoded frame.
    ///
    /// This is primarily useful for debugging and offline comparison tools.
    pub fn last_joc_matrices(&self) -> &JocObjectMatrices {
        self.joc_state.last_frame_matrices()
    }

    /// Configure the metadata / aux diagnostic log level for this decoder instance.
    pub fn set_debug_log_level(&mut self, level: log::Level) {
        self.debug_log_level = level;
    }

    fn apply_debug_log_level(&self) {
        super::metadata::set_metadata_log_level(self.debug_log_level);
        super::syncframe::set_aux_log_level(self.debug_log_level);
    }

    /// Decode one complete access unit into dynamic object PCM.
    ///
    /// Returns `Ok(None)` when the frame is valid E-AC-3 but does not contain the object payloads
    /// needed for this stage.
    ///
    /// On `Err`, the decoder's cross-frame state is reset (see
    /// [`PcmDecoder::push_access_unit`]).
    pub fn push_access_unit(
        &mut self,
        access_unit: &[u8],
    ) -> Result<Option<ObjectPcmPushResult>, ParseError> {
        self.push_access_unit_inner(access_unit).inspect_err(|_| {
            self.reset_decode_state();
        })
    }

    fn push_access_unit_inner(
        &mut self,
        access_unit: &[u8],
    ) -> Result<Option<ObjectPcmPushResult>, ParseError> {
        self.apply_debug_log_level();
        let info = inspect_access_unit_with_metadata_state(
            access_unit,
            &mut self.metadata_state,
            Some(&mut self.aux_state),
        )?;

        if access_unit.len() < info.frame_size {
            return Err(ParseError::TruncatedFrame {
                expected: info.frame_size,
                available: access_unit.len(),
            });
        }
        if access_unit.len() != info.frame_size {
            return Err(ParseError::TrailingData {
                expected: info.frame_size,
                provided: access_unit.len(),
            });
        }

        let joc = info.payloads().find_map(|payload| match &payload.parsed {
            ParsedEmdfPayloadData::Joc(joc) => Some(joc.clone()),
            _ => None,
        });
        let Some(joc) = joc else {
            // A legal non-JOC unit is still part of the core bitstream. Decode
            // it so IMDCT overlap/block-syntax state advances exactly as it
            // does in PcmDecoder, then break all JOC differential/QMF history.
            let _ = decode_core_pcm_frame_with_state(access_unit, &info, &mut self.core_state)?;
            self.joc_state.reset();
            self.frames_seen += 1;
            return Ok(None);
        };

        let mut core = decode_core_pcm_frame_with_state(access_unit, &info, &mut self.core_state)?;
        let object_channels = self.joc_state.decode_frame(&core, &joc)?;
        self.joc_state.delay_core_frame(&mut core);
        let object_active = joc.objects.iter().map(|object| object.active).collect();
        let oamd_payloads = info
            .payloads()
            .filter_map(|payload| match &payload.parsed {
                ParsedEmdfPayloadData::Oamd(oamd) => {
                    Some((oamd.clone(), payload.info.sample_offset))
                }
                _ => None,
            })
            .collect();

        self.frames_seen += 1;
        Ok(Some(ObjectPcmPushResult {
            frames_seen: self.frames_seen,
            info,
            pcm: ObjectPcmFrame {
                core,
                object_channels,
                object_active,
                joc,
                oamd_payloads,
            },
        }))
    }

    /// Decode dynamic object PCM from a dependent access unit using externally decoded core PCM.
    ///
    /// On `Err`, the decoder's cross-frame state is reset (see
    /// [`PcmDecoder::push_access_unit`]).
    pub fn push_access_unit_with_core(
        &mut self,
        access_unit: &[u8],
        core: CorePcmFrame,
    ) -> Result<Option<ObjectPcmPushResult>, ParseError> {
        self.push_access_unit_with_core_inner(access_unit, core)
            .inspect_err(|_| {
                self.reset_decode_state();
            })
    }

    fn push_access_unit_with_core_inner(
        &mut self,
        access_unit: &[u8],
        core: CorePcmFrame,
    ) -> Result<Option<ObjectPcmPushResult>, ParseError> {
        self.apply_debug_log_level();
        let info = inspect_access_unit_with_metadata_state(
            access_unit,
            &mut self.metadata_state,
            Some(&mut self.aux_state),
        )?;

        if access_unit.len() < info.frame_size {
            return Err(ParseError::TruncatedFrame {
                expected: info.frame_size,
                available: access_unit.len(),
            });
        }
        if access_unit.len() != info.frame_size {
            return Err(ParseError::TrailingData {
                expected: info.frame_size,
                provided: access_unit.len(),
            });
        }

        let joc = info.payloads().find_map(|payload| match &payload.parsed {
            ParsedEmdfPayloadData::Joc(joc) => Some(joc.clone()),
            _ => None,
        });
        let Some(joc) = joc else {
            self.joc_state.reset();
            self.frames_seen += 1;
            return Ok(None);
        };

        let mut core = core;
        let object_channels = self.joc_state.decode_frame(&core, &joc)?;
        self.joc_state.delay_core_frame(&mut core);
        let object_active = joc.objects.iter().map(|object| object.active).collect();
        let oamd_payloads = info
            .payloads()
            .filter_map(|payload| match &payload.parsed {
                ParsedEmdfPayloadData::Oamd(oamd) => {
                    Some((oamd.clone(), payload.info.sample_offset))
                }
                _ => None,
            })
            .collect();

        self.frames_seen += 1;
        Ok(Some(ObjectPcmPushResult {
            frames_seen: self.frames_seen,
            info,
            pcm: ObjectPcmFrame {
                core,
                object_channels,
                object_active,
                joc,
                oamd_payloads,
            },
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JOC_FIXTURE: &[u8] = include_bytes!("../../tests/data/short_packet_independent_joc.bin");
    const NO_JOC_FIXTURE: &[u8] = include_bytes!("../../tests/data/aht_independent_stereo.bin");

    #[test]
    fn sparse_comparison_preference_survives_reset_and_non_joc_boundaries() {
        let mut decoder = ObjectPcmDecoder::new();
        assert!(!decoder.joc_sparse_predictor_restart());
        decoder.set_joc_sparse_predictor_restart(true);
        decoder.push_access_unit(JOC_FIXTURE).unwrap();
        decoder.push_access_unit(NO_JOC_FIXTURE).unwrap();
        assert!(decoder.joc_sparse_predictor_restart());
        decoder.reset();
        assert!(decoder.joc_sparse_predictor_restart());
        decoder.set_joc_sparse_predictor_restart(false);
        assert!(!decoder.joc_sparse_predictor_restart());
    }

    #[test]
    fn object_decoder_advances_core_and_resets_joc_on_no_joc_frame() {
        let mut decoder = ObjectPcmDecoder::default();
        decoder
            .push_access_unit(JOC_FIXTURE)
            .expect("JOC fixture must decode")
            .expect("fixture carries JOC");
        assert!(!decoder.last_joc_matrices().is_empty());
        assert_eq!(decoder.core_state.chinspx_snapshot().len(), 5);

        let result = decoder
            .push_access_unit(NO_JOC_FIXTURE)
            .expect("legal non-JOC frame must decode");

        assert!(result.is_none());
        assert_eq!(decoder.frames_seen(), 2);
        assert_eq!(
            decoder.core_state.chinspx_snapshot().len(),
            2,
            "the non-JOC stereo frame must advance/reconfigure core syntax state"
        );
        assert!(decoder.last_joc_matrices().is_empty());
    }

    #[test]
    fn object_decoder_with_external_core_resets_joc_on_no_joc_frame() {
        let mut decoder = ObjectPcmDecoder::default();
        let decoded = decoder
            .push_access_unit(JOC_FIXTURE)
            .expect("JOC fixture must decode")
            .expect("fixture carries JOC");
        assert!(!decoder.last_joc_matrices().is_empty());

        let result = decoder
            .push_access_unit_with_core(NO_JOC_FIXTURE, decoded.pcm.core)
            .expect("legal non-JOC frame must be accepted");

        assert!(result.is_none());
        assert_eq!(decoder.frames_seen(), 2);
        assert!(decoder.last_joc_matrices().is_empty());
    }

    #[test]
    fn chanmap_0x1a00_maps_to_side_and_back_surrounds() {
        // The common 7.1 channel-extension chanmap (Ls, Rs, Lrs/Rrs).
        assert_eq!(
            dependent_chanmap_positions(0x1A00),
            vec![
                BedChannel::SurroundLeft,
                BedChannel::SurroundRight,
                BedChannel::RearLeft,
                BedChannel::RearRight,
            ]
        );
    }
}
