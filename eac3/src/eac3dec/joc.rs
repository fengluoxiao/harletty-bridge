// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::needless_range_loop)]

use std::sync::OnceLock;

use super::joc_input::{INPUT_DELAY_SAMPLES, JocInputConditioner};
use super::metadata::{JocObject, JocObjectData, JocPayload};
use super::pcm::CorePcmFrame;
use super::qmf::{QMF_SUBBANDS, QmfSubbands, QuadratureMirrorFilterBank};
use super::syncframe::ParseError;
use crate::BedChannel;

const JOC_INPUT_5_X: [BedChannel; 5] = [
    BedChannel::FrontLeft,
    BedChannel::FrontRight,
    BedChannel::Center,
    BedChannel::SurroundLeft,
    BedChannel::SurroundRight,
];

const JOC_INPUT_7_X: [BedChannel; 7] = [
    BedChannel::FrontLeft,
    BedChannel::FrontRight,
    BedChannel::Center,
    BedChannel::SurroundLeft,
    BedChannel::SurroundRight,
    BedChannel::RearLeft,
    BedChannel::RearRight,
];

const JOC_INPUT_5_X_2: [BedChannel; 7] = [
    BedChannel::FrontLeft,
    BedChannel::FrontRight,
    BedChannel::Center,
    BedChannel::SurroundLeft,
    BedChannel::SurroundRight,
    BedChannel::TopFrontLeft,
    BedChannel::TopFrontRight,
];

/// Observable analysis+synthesis latency of the normative 64-band complex QMF.
/// Base delay only; ObjectPcmFrame::processing_latency_samples also includes
/// format-scoped input conditioning when enabled.
pub const JOC_QMF_LATENCY_SAMPLES: usize = 577;

pub(super) fn processing_latency_samples(core: &CorePcmFrame, joc: &JocPayload) -> usize {
    if core.sample_rate == 48_000
        && core.fullband_channels.len() == 5
        && joc.downmix_config == 3
        && joc.channel_count == 5
    {
        JOC_QMF_LATENCY_SAMPLES + INPUT_DELAY_SAMPLES
    } else {
        JOC_QMF_LATENCY_SAMPLES
    }
}

const JOC_PARAMETER_BAND_BOUNDARIES: [&[u8]; 8] = [
    &[0],
    &[0, 3, 14],
    &[0, 1, 3, 9, 23],
    &[0, 1, 2, 4, 8, 14, 23],
    &[0, 1, 2, 3, 5, 7, 9, 14, 23],
    &[0, 1, 2, 3, 4, 6, 8, 11, 14, 18, 23, 35],
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 18, 23, 35],
    &[
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 23, 26, 30, 35, 41, 48,
    ],
];

pub type JocSubbandMatrix = Vec<[f32; 64]>;
pub type JocTimeslotMatrices = Vec<JocSubbandMatrix>;
pub type JocObjectMatrices = Vec<JocTimeslotMatrices>;

type SubbandMatrix = JocSubbandMatrix;
type TimeslotMatrices = JocTimeslotMatrices;

#[derive(Debug)]
struct SampleDelay {
    history: Vec<f32>,
    cursor: usize,
}

impl Default for SampleDelay {
    fn default() -> Self {
        Self {
            history: vec![0.0; JOC_QMF_LATENCY_SAMPLES],
            cursor: 0,
        }
    }
}

impl SampleDelay {
    fn with_latency(samples: usize) -> Self {
        Self {
            history: vec![0.0; samples],
            cursor: 0,
        }
    }
    fn process(&mut self, samples: &mut [f32]) {
        for sample in samples {
            std::mem::swap(sample, &mut self.history[self.cursor]);
            self.cursor += 1;
            if self.cursor == self.history.len() {
                self.cursor = 0;
            }
        }
    }
}

#[derive(Debug, Default)]
struct CoreDelayState {
    latency: usize,
    sample_rate: Option<u32>,
    layout: Vec<BedChannel>,
    fullband: Vec<SampleDelay>,
    lfe: Option<SampleDelay>,
}

impl CoreDelayState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn process(&mut self, core: &mut CorePcmFrame, latency: usize) {
        let lfe_present = core.lfe_channel.is_some();
        if self.latency != latency
            || self.sample_rate != Some(core.sample_rate)
            || self.layout != core.fullband_channel_order
            || self.fullband.len() != core.fullband_channels.len()
            || self.lfe.is_some() != lfe_present
        {
            self.latency = latency;
            self.sample_rate = Some(core.sample_rate);
            self.layout.clone_from(&core.fullband_channel_order);
            self.fullband = (0..core.fullband_channels.len())
                .map(|_| SampleDelay::with_latency(latency))
                .collect();
            self.lfe = lfe_present.then(|| SampleDelay::with_latency(latency));
        }

        for (delay, channel) in self.fullband.iter_mut().zip(&mut core.fullband_channels) {
            delay.process(channel);
        }
        if let (Some(delay), Some(channel)) = (&mut self.lfe, &mut core.lfe_channel) {
            delay.process(channel);
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct JocObjectDecoderState {
    prev_matrix: Vec<SubbandMatrix>,
    mix_matrix: Vec<[SubbandMatrix; 2]>,
    timeslot_offsets: Vec<[u8; 2]>,
    forward_qmf: Vec<QuadratureMirrorFilterBank>,
    inverse_qmf: Vec<QuadratureMirrorFilterBank>,
    inverse_history: Vec<bool>,
    analysis: Vec<QmfSubbands>,
    core_delay: CoreDelayState,
    input_conditioner: JocInputConditioner,
    input_conditioning_enabled: bool,
    // User-selected predictor; unlike signal history, this survives resets.
    sparse_predictor_restart: bool,
    last_frame_matrices: JocObjectMatrices,
    last_sequence_counter: Option<u16>,
    last_configuration: Option<(u8, usize, usize, u32, usize)>,
}

impl JocObjectDecoderState {
    pub fn set_sparse_predictor_restart(&mut self, enabled: bool) {
        // Keep QMF, companion delay and previous matrices continuous. The new
        // rule is applied when the next sparse parameter point is decoded.
        self.sparse_predictor_restart = enabled;
    }

    pub fn sparse_predictor_restart(&self) -> bool { self.sparse_predictor_restart }

    pub fn reset(&mut self) {
        self.clear_reconstruction_state();
        self.last_sequence_counter = None;
        self.last_configuration = None;
    }

    fn clear_reconstruction_state(&mut self) {
        self.prev_matrix.clear();
        self.mix_matrix.clear();
        self.timeslot_offsets.clear();
        self.forward_qmf.clear();
        self.inverse_qmf.clear();
        self.inverse_history.clear();
        self.analysis.clear();
        self.core_delay.reset();
        self.input_conditioner.reset();
        self.input_conditioning_enabled = false;
        self.last_frame_matrices.clear();
    }

    pub fn decode_frame(
        &mut self,
        core: &CorePcmFrame,
        joc: &JocPayload,
    ) -> Result<Vec<Vec<f32>>, ParseError> {
        let mut objects = Vec::new();
        self.decode_frame_into(core, joc, &mut objects)?;
        Ok(objects)
    }

    pub fn decode_frame_into(
        &mut self,
        core: &CorePcmFrame,
        joc: &JocPayload,
        objects: &mut Vec<Vec<f32>>,
    ) -> Result<(), ParseError> {
        let input_order = joc_input_order(joc.downmix_config)?;
        if joc.channel_count != input_order.len() {
            return Err(ParseError::InvalidHeader("joc-channel-count"));
        }
        let samples = core.samples_per_channel();
        if samples == 0 || !samples.is_multiple_of(QMF_SUBBANDS) {
            return Err(ParseError::InvalidHeader("joc-frame-samples"));
        }

        let conditioning_enabled = processing_latency_samples(core, joc) > JOC_QMF_LATENCY_SAMPLES;
        let configuration = (
            joc.downmix_config,
            joc.channel_count,
            joc.object_count,
            core.sample_rate,
            samples,
        );
        let sequence_continues = self
            .last_sequence_counter
            .is_some_and(|previous| joc_sequence_is_contiguous(previous, joc.sequence_counter));
        if !sequence_continues
            || self.last_configuration != Some(configuration)
            || self.input_conditioning_enabled != conditioning_enabled
        {
            // A zero/discontinuous sequence counter marks the first frame after a
            // splice. Matrix interpolation and both QMF banks must start without
            // history from the preceding segment (ETSI TS 103 420 §6.3.3.3).
            self.clear_reconstruction_state();
        }
        self.input_conditioning_enabled = conditioning_enabled;
        self.last_sequence_counter = Some(joc.sequence_counter);
        self.last_configuration = Some(configuration);

        let input_indices = map_input_channel_indices(core, input_order)?;
        let timeslots = samples / QMF_SUBBANDS;
        self.reconfigure(joc.channel_count, joc.object_count);
        // These matrices already contain the signaled timeslot interpolation;
        // another frame-rate filter delays object gains and adds boundary steps.
        self.build_frame_matrices(joc, timeslots, conditioning_enabled)?;
        prepare_object_output_buffers(objects, joc.object_count, samples);
        self.analysis.resize(joc.channel_count, QmfSubbands::zero());
        let analysis = &mut self.analysis[..joc.channel_count];

        for timeslot in 0..timeslots {
            let sample_offset = timeslot * QMF_SUBBANDS;
            for (joc_channel, core_channel) in input_indices.iter().enumerate() {
                analysis[joc_channel] = self.forward_qmf[joc_channel].process_forward(
                    &core.fullband_channels[*core_channel]
                        [sample_offset..sample_offset + QMF_SUBBANDS],
                );
            }

            if conditioning_enabled {
                self.input_conditioner.process(analysis);
            }

            for object_index in 0..joc.object_count {
                let active = joc.objects[object_index].active;
                let matrix = &self.last_frame_matrices[object_index][timeslot];
                let output =
                    &mut objects[object_index][sample_offset..sample_offset + QMF_SUBBANDS];
                if !active && !self.inverse_history[object_index] {
                    output.fill(0.0);
                    continue;
                }

                let mut mixed = QmfSubbands::zero();
                for (channel_index, gains) in matrix.iter().enumerate() {
                    for subband in 0..QMF_SUBBANDS {
                        mixed.real[subband] +=
                            analysis[channel_index].real[subband] * gains[subband];
                        mixed.imaginary[subband] +=
                            analysis[channel_index].imaginary[subband] * gains[subband];
                    }
                }

                self.inverse_qmf[object_index].process_inverse(&mixed, output);
                if active {
                    self.inverse_history[object_index] = true;
                }
            }
        }

        Ok(())
    }

    pub fn delay_core_frame(&mut self, core: &mut CorePcmFrame) {
        let latency = JOC_QMF_LATENCY_SAMPLES
            + if self.input_conditioning_enabled {
                INPUT_DELAY_SAMPLES
            } else {
                0
            };
        self.core_delay.process(core, latency);
    }

    pub fn last_frame_matrices(&self) -> &JocObjectMatrices {
        &self.last_frame_matrices
    }

    fn reconfigure(&mut self, channel_count: usize, object_count: usize) {
        self.forward_qmf
            .resize_with(channel_count, QuadratureMirrorFilterBank::new);
        if self.forward_qmf.len() > channel_count {
            self.forward_qmf.truncate(channel_count);
        }

        self.inverse_qmf
            .resize_with(object_count, QuadratureMirrorFilterBank::new);
        if self.inverse_qmf.len() > object_count {
            self.inverse_qmf.truncate(object_count);
        }

        self.inverse_history.resize(object_count, false);
        if self.inverse_history.len() > object_count {
            self.inverse_history.truncate(object_count);
        }
        self.analysis.resize(channel_count, QmfSubbands::zero());
        if self.analysis.len() > channel_count {
            self.analysis.truncate(channel_count);
        }

        self.prev_matrix
            .resize_with(object_count, || vec![[0.0; QMF_SUBBANDS]; channel_count]);
        if self.prev_matrix.len() > object_count {
            self.prev_matrix.truncate(object_count);
        }
        for object in &mut self.prev_matrix {
            object.resize(channel_count, [0.0; QMF_SUBBANDS]);
            if object.len() > channel_count {
                object.truncate(channel_count);
            }
        }

        self.mix_matrix.resize_with(object_count, || {
            [
                vec![[0.0; QMF_SUBBANDS]; channel_count],
                vec![[0.0; QMF_SUBBANDS]; channel_count],
            ]
        });
        if self.mix_matrix.len() > object_count {
            self.mix_matrix.truncate(object_count);
        }
        for object in &mut self.mix_matrix {
            for slot in object {
                slot.resize(channel_count, [0.0; QMF_SUBBANDS]);
                if slot.len() > channel_count {
                    slot.truncate(channel_count);
                }
            }
        }

        self.timeslot_offsets.resize(object_count, [0; 2]);
        if self.timeslot_offsets.len() > object_count {
            self.timeslot_offsets.truncate(object_count);
        }
    }

    fn build_frame_matrices(
        &mut self,
        joc: &JocPayload,
        timeslots: usize,
        cumulative_sparse: bool,
    ) -> Result<(), ParseError> {
        ensure_object_matrix_storage(
            &mut self.last_frame_matrices,
            joc.object_count,
            timeslots,
            joc.channel_count,
        );
        for object_index in 0..joc.object_count {
            let object = joc
                .objects
                .get(object_index)
                .ok_or(ParseError::InvalidHeader("joc-object"))?;
            let prev_matrix = &mut self.prev_matrix[object_index];
            let mix_matrix = &mut self.mix_matrix[object_index];
            let timeslot_offsets = &mut self.timeslot_offsets[object_index];
            decode_parameter_points(
                mix_matrix,
                timeslot_offsets,
                object,
                joc.channel_count,
                cumulative_sparse,
                self.sparse_predictor_restart,
            )?;
            build_object_timeslots(
                prev_matrix,
                mix_matrix,
                *timeslot_offsets,
                object,
                timeslots,
                &mut self.last_frame_matrices[object_index],
            )?;
        }
        Ok(())
    }
}

fn joc_sequence_is_contiguous(previous: u16, current: u16) -> bool {
    if current == 0 {
        return false;
    }
    let expected = if previous == 1023 { 1 } else { previous + 1 };
    current == expected
}

fn prepare_object_output_buffers(output: &mut Vec<Vec<f32>>, object_count: usize, samples: usize) {
    output.resize_with(object_count, Vec::new);
    if output.len() > object_count {
        output.truncate(object_count);
    }
    for channel in output.iter_mut() {
        if channel.len() != samples {
            channel.resize(samples, 0.0);
        }
    }
}

fn ensure_object_matrix_storage(
    storage: &mut JocObjectMatrices,
    object_count: usize,
    timeslots: usize,
    channel_count: usize,
) {
    storage.resize_with(object_count, Vec::new);
    if storage.len() > object_count {
        storage.truncate(object_count);
    }
    for object in storage.iter_mut() {
        object.resize_with(timeslots, Vec::new);
        if object.len() > timeslots {
            object.truncate(timeslots);
        }
        for timeslot in object.iter_mut() {
            timeslot.resize(channel_count, [0.0; QMF_SUBBANDS]);
            if timeslot.len() > channel_count {
                timeslot.truncate(channel_count);
            }
        }
    }
}

fn build_object_timeslots(
    prev_matrix: &mut SubbandMatrix,
    mix_matrix: &[SubbandMatrix; 2],
    timeslot_offsets: [u8; 2],
    object: &JocObject,
    timeslots: usize,
    output: &mut TimeslotMatrices,
) -> Result<(), ParseError> {
    if !object.active {
        // `b_joc_obj_present` means this access unit carries no new side
        // information for the object. Keep its ordinal's prior matrix alive;
        // after a splice that state is the required all-zero initialization.
        for matrix in output.iter_mut() {
            copy_matrix(matrix, prev_matrix);
        }
        return Ok(());
    }

    let bands_index = object
        .bands_index
        .ok_or(ParseError::InvalidHeader("joc_num_bands_idx"))? as usize;
    let mapping = expanded_parameter_band_mapping(bands_index)?;
    if object.data_points == 1 {
        if object.steep_slope {
            let split = usize::from(timeslot_offsets[0]).min(timeslots);
            for (timeslot, matrix) in output.iter_mut().enumerate() {
                if timeslot < split {
                    copy_matrix(matrix, prev_matrix);
                } else {
                    copy_matrix_mapped(matrix, &mix_matrix[0], mapping);
                }
            }
        } else {
            for (timeslot, matrix) in output.iter_mut().enumerate() {
                let lerp = (timeslot + 1) as f32 / timeslots as f32;
                lerp_matrix_to_mapped(matrix, prev_matrix, &mix_matrix[0], mapping, lerp);
            }
        }
    } else if object.steep_slope {
        let first_split = usize::from(timeslot_offsets[0]).min(timeslots);
        let second_split = usize::from(timeslot_offsets[1]).min(timeslots);
        for (timeslot, matrix) in output.iter_mut().enumerate() {
            if timeslot < first_split {
                copy_matrix(matrix, prev_matrix);
            } else if timeslot < second_split {
                copy_matrix_mapped(matrix, &mix_matrix[0], mapping);
            } else {
                copy_matrix_mapped(matrix, &mix_matrix[1], mapping);
            }
        }
    } else {
        let first_half = (timeslots >> 1).max(1);
        for (timeslot, matrix) in output.iter_mut().enumerate() {
            let timeslot_index = timeslot + 1;
            if timeslot_index <= first_half {
                let lerp = timeslot_index as f32 / first_half as f32;
                lerp_matrix_to_mapped(matrix, prev_matrix, &mix_matrix[0], mapping, lerp);
            } else {
                let second_len = (timeslots - first_half).max(1);
                let lerp = (timeslot_index - first_half) as f32 / second_len as f32;
                lerp_matrix_mapped(matrix, &mix_matrix[0], &mix_matrix[1], mapping, lerp);
            }
        }
    }

    update_prev_matrix(prev_matrix, &mix_matrix[object.data_points - 1], mapping);
    Ok(())
}

fn joc_input_order(downmix_config: u8) -> Result<&'static [BedChannel], ParseError> {
    match downmix_config {
        0 | 3 => Ok(&JOC_INPUT_5_X),
        1 => Ok(&JOC_INPUT_7_X),
        2 | 4 => Ok(&JOC_INPUT_5_X_2),
        _ => Err(ParseError::UnsupportedFeature("joc_dmx_config_idx")),
    }
}

fn map_input_channel_indices(
    core: &CorePcmFrame,
    input_order: &[BedChannel],
) -> Result<Vec<usize>, ParseError> {
    input_order
        .iter()
        .map(|channel| {
            core.fullband_channel_order
                .iter()
                .position(|candidate| candidate == channel)
                .ok_or(ParseError::UnsupportedFeature("joc-input-layout"))
        })
        .collect()
}

fn decode_parameter_points(
    mix_matrix: &mut [SubbandMatrix; 2],
    timeslot_offsets: &mut [u8; 2],
    object: &JocObject,
    channel_count: usize,
    cumulative_sparse: bool,
    sparse_predictor_restart: bool,
) -> Result<(), ParseError> {
    // `mix_matrix` and offsets are persistent decoder scratch. Clear both data
    // point slots every frame so a one-point object can never consume the stale
    // second point from a previous frame (ETSI TS 103 420 §6.6.5).
    *timeslot_offsets = [0; 2];
    for data_point in mix_matrix.iter_mut() {
        for channel in data_point.iter_mut() {
            channel.fill(0.0);
        }
    }
    if !object.active {
        return Ok(());
    }

    let quantization_table = object
        .quantization_table
        .ok_or(ParseError::InvalidHeader("joc_num_quant_idx"))?
        as usize;
    let bands = object.bands;
    let data_points = object.data_points;
    let data = object
        .data
        .as_ref()
        .ok_or(ParseError::InvalidHeader("joc-object-data"))?;

    if object.steep_slope {
        for (slot, offset) in object.timeslot_offsets.iter().copied().enumerate() {
            timeslot_offsets[slot] = offset;
        }
    }

    match data {
        JocObjectData::Dense { matrices } => {
            if matrices.len() != data_points {
                return Err(ParseError::InvalidHeader("joc_dense_points"));
            }
            let nquant = if quantization_table == 0 { 96 } else { 192 };
            let center = nquant / 2;
            let gain_step = 820.0f32 / (4096.0 * (1 + quantization_table) as f32);
            for (data_point, source) in matrices.iter().enumerate() {
                if source.len() != channel_count {
                    return Err(ParseError::InvalidHeader("joc_dense_channels"));
                }
                for (channel_index, source_channel) in source.iter().enumerate() {
                    if source_channel.len() != bands {
                        return Err(ParseError::InvalidHeader("joc_dense_bands"));
                    }
                    let channel = &mut mix_matrix[data_point][channel_index];
                    let mut current = 0usize;
                    for (band_index, value) in source_channel.iter().enumerate() {
                        current = if band_index == 0 {
                            (center + usize::from(*value)) % nquant
                        } else {
                            (current + usize::from(*value)) % nquant
                        };
                        channel[band_index] = (current as f32 - center as f32) * gain_step;
                    }
                }
            }
        }
        JocObjectData::Sparse {
            channel_indices,
            vectors,
        } => {
            if channel_indices.len() != data_points || vectors.len() != data_points {
                return Err(ParseError::InvalidHeader("joc_sparse_points"));
            }
            let nquant = if quantization_table == 0 { 96 } else { 192 };
            let sparse_offset = if quantization_table == 0 { 50 } else { 100 };
            let center = nquant / 2;
            let gain_step = 820.0f32 / (4096.0 * (1 + quantization_table) as f32);
            for data_point in 0..data_points {
                let raw_indices = &channel_indices[data_point];
                let vector = &vectors[data_point];
                if raw_indices.len() != bands || vector.len() != bands {
                    return Err(ParseError::InvalidHeader("joc_sparse_bands"));
                }
                // Unselected channels are zero in the conditioned path. One
                // reconstructed channel carries across bands. By default the
                // scalar does too; the optional comparison policy restarts it
                // from the sparse offset when the selected input changes.
                let initial = if cumulative_sparse {
                    center
                } else {
                    sparse_offset
                };
                let mut quantized = vec![vec![initial; bands]; channel_count];
                let mut previous_channel = 0usize;
                let mut scalar = sparse_offset;
                for band_index in 0..bands {
                    let channel_index = if band_index == 0 {
                        raw_indices[0] as usize
                    } else if cumulative_sparse {
                        (previous_channel + raw_indices[band_index] as usize) % channel_count
                    } else {
                        (raw_indices[band_index - 1] as usize + raw_indices[band_index] as usize)
                            % channel_count
                    };
                    if channel_index >= channel_count {
                        return Err(ParseError::InvalidHeader("joc_sparse_channel"));
                    }
                    let predictor = if cumulative_sparse {
                        if sparse_predictor_restart
                            && (band_index == 0 || channel_index != previous_channel)
                        {
                            sparse_offset
                        } else {
                            scalar
                        }
                    } else if band_index == 0 {
                        sparse_offset
                    } else {
                        quantized[channel_index][band_index - 1]
                    };
                    scalar = (predictor + vector[band_index] as usize) % nquant;
                    quantized[channel_index][band_index] = scalar;
                    previous_channel = channel_index;
                }
                for (channel_index, channel) in quantized.into_iter().enumerate() {
                    for (band_index, value) in channel.into_iter().enumerate() {
                        mix_matrix[data_point][channel_index][band_index] =
                            (value as f32 - center as f32) * gain_step;
                    }
                }
            }
        }
    }
    Ok(())
}

fn expanded_parameter_band_mapping(
    bands_index: usize,
) -> Result<&'static [u8; QMF_SUBBANDS], ParseError> {
    static CACHE: OnceLock<[[u8; QMF_SUBBANDS]; 8]> = OnceLock::new();
    let cache = CACHE.get_or_init(|| {
        let mut expanded = [[0u8; QMF_SUBBANDS]; 8];
        for (index, boundaries) in JOC_PARAMETER_BAND_BOUNDARIES.iter().enumerate() {
            for subband in 0..QMF_SUBBANDS {
                let parameter_band = match boundaries.binary_search(&(subband as u8)) {
                    Ok(found) => found,
                    Err(insert) => insert.saturating_sub(1),
                };
                expanded[index][subband] = parameter_band as u8;
            }
        }
        expanded
    });
    cache
        .get(bands_index)
        .ok_or(ParseError::InvalidHeader("joc_num_bands_idx"))
}

fn copy_matrix(target: &mut SubbandMatrix, source: &[[f32; QMF_SUBBANDS]]) {
    for (dst, src) in target.iter_mut().zip(source.iter()) {
        *dst = *src;
    }
}

fn copy_matrix_mapped(
    target: &mut SubbandMatrix,
    source: &[[f32; QMF_SUBBANDS]],
    mapping: &[u8; QMF_SUBBANDS],
) {
    for (dst, src) in target.iter_mut().zip(source.iter()) {
        for subband in 0..QMF_SUBBANDS {
            dst[subband] = src[mapping[subband] as usize];
        }
    }
}

fn lerp_matrix_to_mapped(
    target: &mut SubbandMatrix,
    from: &[[f32; QMF_SUBBANDS]],
    to: &[[f32; QMF_SUBBANDS]],
    mapping: &[u8; QMF_SUBBANDS],
    lerp: f32,
) {
    for ((dst, src_from), src_to) in target.iter_mut().zip(from.iter()).zip(to.iter()) {
        for subband in 0..QMF_SUBBANDS {
            let parameter_band = mapping[subband] as usize;
            let target_value = src_to[parameter_band];
            dst[subband] = src_from[subband] + (target_value - src_from[subband]) * lerp;
        }
    }
}

fn lerp_matrix_mapped(
    target: &mut SubbandMatrix,
    from: &[[f32; QMF_SUBBANDS]],
    to: &[[f32; QMF_SUBBANDS]],
    mapping: &[u8; QMF_SUBBANDS],
    lerp: f32,
) {
    for ((dst, src_from), src_to) in target.iter_mut().zip(from.iter()).zip(to.iter()) {
        for subband in 0..QMF_SUBBANDS {
            let parameter_band = mapping[subband] as usize;
            let from_value = src_from[parameter_band];
            let to_value = src_to[parameter_band];
            dst[subband] = from_value + (to_value - from_value) * lerp;
        }
    }
}

fn update_prev_matrix(
    prev_matrix: &mut SubbandMatrix,
    source: &[[f32; QMF_SUBBANDS]],
    mapping: &[u8; QMF_SUBBANDS],
) {
    for (dst, src) in prev_matrix.iter_mut().zip(source.iter()) {
        for subband in 0..QMF_SUBBANDS {
            dst[subband] = src[mapping[subband] as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CoreDelayState, JOC_QMF_LATENCY_SAMPLES, JocObjectDecoderState, QMF_SUBBANDS,
        QuadratureMirrorFilterBank, SampleDelay, build_object_timeslots, decode_parameter_points,
        expanded_parameter_band_mapping, joc_input_order, joc_sequence_is_contiguous,
        map_input_channel_indices,
    };
    use crate::{BedChannel, CorePcmFrame, JocObject, JocObjectData, JocPayload};

    #[test]
    fn sample_delay_preserves_exact_latency_across_frames() {
        let mut delay = SampleDelay::default();
        let mut first: Vec<f32> = (1..=400).map(|sample| sample as f32).collect();
        let mut second: Vec<f32> = (401..=800).map(|sample| sample as f32).collect();

        delay.process(&mut first);
        delay.process(&mut second);

        let mut output = first;
        output.extend(second);
        assert!(
            output[..JOC_QMF_LATENCY_SAMPLES]
                .iter()
                .all(|sample| *sample == 0.0)
        );
        assert_eq!(output[JOC_QMF_LATENCY_SAMPLES], 1.0);
        assert_eq!(output[799], (800 - JOC_QMF_LATENCY_SAMPLES) as f32);
    }

    #[test]
    fn core_delay_discards_history_when_sample_rate_changes() {
        let mut delay = CoreDelayState::default();
        let mut first = CorePcmFrame {
            sample_rate: 48_000,
            fullband_channel_order: vec![BedChannel::FrontLeft],
            fullband_channels: vec![vec![1.0; JOC_QMF_LATENCY_SAMPLES]],
            lfe_channel: None,
        };
        delay.process(&mut first, JOC_QMF_LATENCY_SAMPLES);
        assert!(
            first.fullband_channels[0]
                .iter()
                .all(|sample| *sample == 0.0)
        );

        let mut switched = CorePcmFrame {
            sample_rate: 44_100,
            fullband_channel_order: vec![BedChannel::FrontLeft],
            fullband_channels: vec![vec![2.0; 64]],
            lfe_channel: None,
        };
        delay.process(&mut switched, JOC_QMF_LATENCY_SAMPLES);

        assert!(
            switched.fullband_channels[0]
                .iter()
                .all(|sample| *sample == 0.0),
            "samples delayed at the old rate must not leak into the new configuration"
        );
    }

    #[test]
    fn joc_configuration_includes_sample_rate_and_frame_samples() {
        fn core(sample_rate: u32, samples: usize) -> CorePcmFrame {
            CorePcmFrame {
                sample_rate,
                fullband_channel_order: vec![
                    BedChannel::FrontLeft,
                    BedChannel::FrontRight,
                    BedChannel::Center,
                    BedChannel::SurroundLeft,
                    BedChannel::SurroundRight,
                ],
                fullband_channels: vec![vec![0.0; samples]; 5],
                lfe_channel: None,
            }
        }

        let mut joc = JocPayload {
            downmix_config: 0,
            channel_count: 5,
            object_count: 1,
            gain: 1.0,
            sequence_counter: 1,
            objects: vec![JocObject {
                active: false,
                bands_index: None,
                bands: 0,
                sparse_coded: false,
                quantization_table: None,
                steep_slope: false,
                data_points: 0,
                timeslot_offsets: Vec::new(),
                data: None,
            }],
        };
        let mut state = JocObjectDecoderState::default();
        state
            .decode_frame(&core(48_000, 64), &joc)
            .expect("initial frame");
        state.prev_matrix[0][0][0] = 9.0;

        joc.sequence_counter = 2;
        state
            .decode_frame(&core(44_100, 64), &joc)
            .expect("sample-rate switch");
        assert_eq!(state.last_configuration, Some((0, 5, 1, 44_100, 64)));
        assert_eq!(state.prev_matrix[0][0][0], 0.0);

        state.prev_matrix[0][0][0] = 7.0;
        joc.sequence_counter = 3;
        state
            .decode_frame(&core(44_100, 128), &joc)
            .expect("sample-count switch");
        assert_eq!(state.last_configuration, Some((0, 5, 1, 44_100, 128)));
        assert_eq!(state.prev_matrix[0][0][0], 0.0);
    }

    #[test]
    fn parameter_band_mapping_expands_last_band() {
        let mapping = expanded_parameter_band_mapping(7).expect("mapping");
        assert_eq!(mapping[0], 0);
        assert_eq!(mapping[48], 22);
        assert_eq!(mapping[63], 22);
    }

    #[test]
    fn acmod7_core_layout_reorders_to_joc_input() {
        let frame = CorePcmFrame {
            sample_rate: 48_000,
            fullband_channel_order: vec![
                BedChannel::FrontLeft,
                BedChannel::Center,
                BedChannel::FrontRight,
                BedChannel::SurroundLeft,
                BedChannel::SurroundRight,
            ],
            fullband_channels: vec![vec![0.0; 64]; 5],
            lfe_channel: Some(vec![0.0; 64]),
        };

        let indices =
            map_input_channel_indices(&frame, joc_input_order(3).unwrap()).expect("indices");
        assert_eq!(indices, vec![0, 2, 1, 3, 4]);
    }

    #[test]
    fn seven_channel_joc_rejects_missing_rear_inputs() {
        let frame = CorePcmFrame {
            sample_rate: 48_000,
            fullband_channel_order: vec![
                BedChannel::FrontLeft,
                BedChannel::FrontRight,
                BedChannel::Center,
                BedChannel::SurroundLeft,
                BedChannel::SurroundRight,
            ],
            fullband_channels: vec![vec![0.0; 64]; 5],
            lfe_channel: Some(vec![0.0; 64]),
        };

        assert!(map_input_channel_indices(&frame, joc_input_order(1).unwrap()).is_err());
    }

    #[test]
    fn five_x_plus_two_uses_top_front_inputs() {
        let frame = CorePcmFrame {
            sample_rate: 48_000,
            fullband_channel_order: vec![
                BedChannel::FrontLeft,
                BedChannel::FrontRight,
                BedChannel::Center,
                BedChannel::SurroundLeft,
                BedChannel::SurroundRight,
                BedChannel::TopFrontLeft,
                BedChannel::TopFrontRight,
            ],
            fullband_channels: vec![vec![0.0; 64]; 7],
            lfe_channel: Some(vec![0.0; 64]),
        };

        let indices =
            map_input_channel_indices(&frame, joc_input_order(4).unwrap()).expect("indices");
        assert_eq!(indices, vec![0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn clipgain_header_does_not_rescale_reconstructed_object_pcm() {
        let core = CorePcmFrame {
            sample_rate: 48_000,
            fullband_channel_order: vec![
                BedChannel::FrontLeft,
                BedChannel::FrontRight,
                BedChannel::Center,
                BedChannel::SurroundLeft,
                BedChannel::SurroundRight,
            ],
            fullband_channels: vec![
                (0..64).map(|sample| sample as f32 * 0.01).collect(),
                (0..64).map(|sample| sample as f32 * -0.02).collect(),
                (0..64).map(|sample| sample as f32 * 0.03).collect(),
                (0..64).map(|sample| sample as f32 * -0.04).collect(),
                (0..64).map(|sample| sample as f32 * 0.05).collect(),
            ],
            lfe_channel: None,
        };
        let object = JocObject {
            active: true,
            bands_index: Some(0),
            bands: 1,
            sparse_coded: false,
            quantization_table: Some(0),
            steep_slope: true,
            data_points: 1,
            timeslot_offsets: vec![0],
            data: Some(JocObjectData::Dense {
                matrices: vec![vec![vec![1], vec![0], vec![0], vec![0], vec![0]]],
            }),
        };
        let base = JocPayload {
            downmix_config: 0,
            channel_count: 5,
            object_count: 1,
            gain: 1.0,
            sequence_counter: 1,
            objects: vec![object.clone()],
        };
        let amplified_header = JocPayload {
            gain: 8.75,
            ..base.clone()
        };

        let mut first = JocObjectDecoderState::default();
        let mut second = JocObjectDecoderState::default();
        let output = first.decode_frame(&core, &base).expect("base JOC PCM");
        let output_with_clipgain = second
            .decode_frame(&core, &amplified_header)
            .expect("clipgain JOC PCM");
        assert_eq!(output, output_with_clipgain);
        assert!(output[0].iter().any(|sample| *sample != 0.0));
    }

    #[test]
    fn decoded_pcm_preserves_signaled_object_gain_ramps_without_extra_frame_smoothing() {
        const FRAME_SAMPLES: usize = 1536;
        const TIMESLOTS: usize = FRAME_SAMPLES / QMF_SUBBANDS;
        let mut core = CorePcmFrame {
            sample_rate: 48_000,
            fullband_channel_order: joc_input_order(0).unwrap().to_vec(),
            fullband_channels: vec![vec![0.0; FRAME_SAMPLES]; 5],
            lfe_channel: None,
        };
        let mut decoder = JocObjectDecoderState::default();
        let mut analysis = QuadratureMirrorFilterBank::new();
        let mut synthesis = [
            QuadratureMirrorFilterBank::new(),
            QuadratureMirrorFilterBank::new(),
        ];
        let mut previous_gain = [0.0_f32; 2];

        // Move a continuous tone between two independent objects, hold it,
        // then redistribute it. The held frames must not keep chasing a gain.
        let coefficient_frames = [[0_u16, 0], [5, 0], [0, 5], [0, 5], [1, 4], [1, 4]];
        for (frame_index, coefficients) in coefficient_frames.iter().enumerate() {
            for (sample, value) in core.fullband_channels[0].iter_mut().enumerate() {
                let time = (frame_index * FRAME_SAMPLES + sample) as f32 / 48_000.0;
                *value = 0.1 * (std::f32::consts::TAU * 1_000.0 * time).sin();
            }
            let joc = JocPayload {
                downmix_config: 0,
                channel_count: 5,
                object_count: 2,
                gain: 1.0,
                sequence_counter: frame_index as u16 + 1,
                objects: coefficients
                    .iter()
                    .map(|&coefficient| JocObject {
                        active: true,
                        bands_index: Some(0),
                        bands: 1,
                        sparse_coded: false,
                        quantization_table: Some(0),
                        steep_slope: false,
                        data_points: 1,
                        timeslot_offsets: Vec::new(),
                        data: Some(JocObjectData::Dense {
                            matrices: vec![vec![
                                vec![coefficient],
                                vec![0],
                                vec![0],
                                vec![0],
                                vec![0],
                            ]],
                        }),
                    })
                    .collect(),
            };
            let actual = decoder.decode_frame(&core, &joc).expect("object PCM");
            let targets = coefficients.map(|value| value as f32 * (820.0 / 4096.0));
            let mut expected = [vec![0.0; FRAME_SAMPLES], vec![0.0; FRAME_SAMPLES]];
            for timeslot in 0..TIMESLOTS {
                let start = timeslot * QMF_SUBBANDS;
                let end = start + QMF_SUBBANDS;
                let input = analysis.process_forward(&core.fullband_channels[0][start..end]);
                for object in 0..2 {
                    let fraction = (timeslot + 1) as f32 / TIMESLOTS as f32;
                    let gain = previous_gain[object]
                        + (targets[object] - previous_gain[object]) * fraction;
                    let mut mixed = input.clone();
                    for value in mixed.real.iter_mut().chain(mixed.imaginary.iter_mut()) {
                        *value *= gain;
                    }
                    synthesis[object].process_inverse(&mixed, &mut expected[object][start..end]);
                }
            }
            for object in 0..2 {
                let max_error = actual[object]
                    .iter()
                    .zip(&expected[object])
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_error < 1e-6,
                    "frame {frame_index} object {object}: PCM error {max_error}"
                );
            }
            previous_gain = targets;
        }
    }

    #[test]
    fn sparse_joc_uses_normative_offsets_and_raw_index_deltas() {
        let object = JocObject {
            active: true,
            bands_index: Some(1),
            bands: 3,
            sparse_coded: true,
            quantization_table: Some(0),
            steep_slope: false,
            data_points: 2,
            timeslot_offsets: Vec::new(),
            data: Some(JocObjectData::Sparse {
                channel_indices: vec![vec![0, 1, 0], vec![1, 0, 1]],
                vectors: vec![vec![4, 5, 6], vec![7, 8, 9]],
            }),
        };

        let mut mix_matrix = [vec![[1.0; 64]; 5], vec![[2.0; 64]; 5]];
        let mut timeslot_offsets = [0; 2];
        decode_parameter_points(&mut mix_matrix, &mut timeslot_offsets, &object, 5, false, false)
            .expect("sparse JOC parameter points");

        let step = 820.0 / 4096.0;
        let neutral = 2.0 * step;
        // Point zero: raw positions [0, 1, 0] select channels [0, 1, 1].
        assert!((mix_matrix[0][0][0] - 6.0 * step).abs() < 1e-6);
        assert!((mix_matrix[0][1][1] - 7.0 * step).abs() < 1e-6);
        assert!((mix_matrix[0][1][2] - 13.0 * step).abs() < 1e-6);
        assert!((mix_matrix[0][2][0] - neutral).abs() < 1e-6);
        // Point one: raw positions [1, 0, 1] select channel 1 at every band.
        assert!((mix_matrix[1][1][0] - 9.0 * step).abs() < 1e-6);
        assert!((mix_matrix[1][1][1] - 17.0 * step).abs() < 1e-6);
        assert!((mix_matrix[1][1][2] - 26.0 * step).abs() < 1e-6);
    }

    #[test]
    fn absent_side_information_reuses_its_own_previous_matrix() {
        let absent = JocObject {
            active: false,
            bands_index: None,
            bands: 0,
            sparse_coded: false,
            quantization_table: None,
            steep_slope: false,
            data_points: 0,
            timeslot_offsets: Vec::new(),
            data: None,
        };
        let mut prev_matrix = vec![[0.0; 64], [0.0; 64]];
        prev_matrix[0].fill(0.25);
        prev_matrix[1].fill(-0.5);
        let mix_matrix = [vec![[9.0; 64]; 2], vec![[8.0; 64]; 2]];
        let mut output = vec![vec![[0.0; 64]; 2]; 3];

        build_object_timeslots(
            &mut prev_matrix,
            &mix_matrix,
            [0; 2],
            &absent,
            3,
            &mut output,
        )
        .expect("absent JOC side information");

        for timeslot in &output {
            assert!(timeslot[0].iter().all(|value| *value == 0.25));
            assert!(timeslot[1].iter().all(|value| *value == -0.5));
        }
        assert!(prev_matrix[0].iter().all(|value| *value == 0.25));
        assert!(prev_matrix[1].iter().all(|value| *value == -0.5));
    }

    #[test]
    fn steep_two_points_use_prev_then_both_current_points() {
        let object = JocObject {
            active: true,
            bands_index: Some(0),
            bands: 1,
            sparse_coded: false,
            quantization_table: Some(0),
            steep_slope: true,
            data_points: 2,
            timeslot_offsets: vec![1, 3],
            data: Some(JocObjectData::Dense {
                matrices: vec![vec![vec![0]], vec![vec![1]]],
            }),
        };

        let mut prev_matrix = vec![[1.0; 64]];
        let mut mix_matrix = [vec![[9.0; 64]], vec![[9.0; 64]]];
        let mut timeslot_offsets = [9; 2];
        decode_parameter_points(&mut mix_matrix, &mut timeslot_offsets, &object, 1, false, false)
            .expect("points");
        let mut output = vec![vec![[0.0; 64]]; 4];
        build_object_timeslots(
            &mut prev_matrix,
            &mix_matrix,
            timeslot_offsets,
            &object,
            4,
            &mut output,
        )
        .expect("timeslots");

        assert!(output[0][0].iter().all(|value| *value == 1.0));
        assert!(output[1][0].iter().all(|value| *value == 0.0));
        assert!(output[2][0].iter().all(|value| *value == 0.0));
        let gain_step = 820.0 / 4096.0;
        assert!(
            output[3][0]
                .iter()
                .all(|value| (*value - gain_step).abs() < 1e-6)
        );
        assert!(
            prev_matrix[0]
                .iter()
                .all(|value| (*value - gain_step).abs() < 1e-6)
        );
    }

    #[test]
    fn steep_single_point_clears_and_ignores_stale_second_slot() {
        let current = JocObject {
            active: true,
            bands_index: Some(0),
            bands: 1,
            sparse_coded: false,
            quantization_table: Some(0),
            steep_slope: true,
            data_points: 1,
            timeslot_offsets: vec![1],
            data: Some(JocObjectData::Dense {
                matrices: vec![vec![vec![0]]],
            }),
        };

        let mut mix_matrix = [vec![[7.0; 64]], vec![[5.0; 64]]];
        let mut timeslot_offsets = [8, 3];
        decode_parameter_points(&mut mix_matrix, &mut timeslot_offsets, &current, 1, false, false)
            .expect("current");

        assert_eq!(timeslot_offsets, [1, 0]);
        assert!(mix_matrix[1][0].iter().all(|value| *value == 0.0));

        let mut prev_matrix = vec![[1.0; 64]];
        let mut output = vec![vec![[0.0; 64]]; 4];
        build_object_timeslots(
            &mut prev_matrix,
            &mix_matrix,
            timeslot_offsets,
            &current,
            4,
            &mut output,
        )
        .expect("timeslots");

        assert!(output[0][0].iter().all(|value| *value == 1.0));
        assert!(
            output[1..]
                .iter()
                .all(|timeslot| timeslot[0].iter().all(|value| *value == 0.0))
        );
        assert!(prev_matrix[0].iter().all(|value| *value == 0.0));
    }

    #[test]
    fn steep_parameter_bands_expand_to_all_qmf_subbands() {
        let object = JocObject {
            active: true,
            bands_index: Some(5),
            bands: 12,
            sparse_coded: false,
            quantization_table: Some(0),
            steep_slope: true,
            data_points: 1,
            timeslot_offsets: vec![0],
            data: Some(JocObjectData::Dense {
                matrices: vec![vec![vec![5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]],
            }),
        };

        let mut mix_matrix = [vec![[0.0; 64]], vec![[0.0; 64]]];
        let mut timeslot_offsets = [0; 2];
        decode_parameter_points(&mut mix_matrix, &mut timeslot_offsets, &object, 1, false, false)
            .expect("points");
        let mut prev_matrix = vec![[0.0; 64]];
        let mut output = vec![vec![[0.0; 64]]; 1];
        build_object_timeslots(
            &mut prev_matrix,
            &mix_matrix,
            timeslot_offsets,
            &object,
            1,
            &mut output,
        )
        .expect("timeslots");

        let expected = 5.0 * 820.0 / 4096.0;
        assert!(
            output[0][0]
                .iter()
                .all(|value| (*value - expected).abs() < 1e-6)
        );
    }

    #[test]
    fn dense_dequantization_uses_normative_steps() {
        let object = JocObject {
            active: true,
            bands_index: Some(0),
            bands: 1,
            sparse_coded: false,
            quantization_table: Some(1),
            steep_slope: false,
            data_points: 1,
            timeslot_offsets: Vec::new(),
            data: Some(JocObjectData::Dense {
                matrices: vec![vec![vec![1]]],
            }),
        };

        let mut mix_matrix = [vec![[0.0; 64]], vec![[0.0; 64]]];
        let mut timeslot_offsets = [0; 2];
        decode_parameter_points(&mut mix_matrix, &mut timeslot_offsets, &object, 1, false, false)
            .expect("points");

        let expected = 820.0 / (4096.0 * 2.0);
        assert!((mix_matrix[0][0][0] - expected).abs() < 1e-6);
    }

    #[test]
    fn joc_sequence_detects_splices_and_wraps() {
        assert!(joc_sequence_is_contiguous(1, 2));
        assert!(joc_sequence_is_contiguous(1023, 1));
        assert!(!joc_sequence_is_contiguous(12, 0));
        assert!(!joc_sequence_is_contiguous(12, 14));
        assert!(!joc_sequence_is_contiguous(1023, 2));
    }
}

#[cfg(test)]
mod conditioning_tests {
    use super::*;
    fn fixture() -> (CorePcmFrame, JocPayload) {
        (
            CorePcmFrame {
                sample_rate: 48_000,
                fullband_channel_order: JOC_INPUT_5_X.to_vec(),
                fullband_channels: vec![vec![1.0; 64]; 5],
                lfe_channel: Some(vec![1.0; 64]),
            },
            JocPayload {
                downmix_config: 3,
                channel_count: 5,
                object_count: 1,
                gain: 1.0,
                sequence_counter: 1,
                objects: vec![JocObject {
                    active: true,
                    bands_index: Some(0),
                    bands: 1,
                    sparse_coded: false,
                    quantization_table: Some(0),
                    steep_slope: false,
                    data_points: 1,
                    timeslot_offsets: vec![],
                    data: Some(JocObjectData::Dense {
                        matrices: vec![vec![vec![5], vec![0], vec![0], vec![0], vec![0]]],
                    }),
                }],
            },
        )
    }
    #[test]
    fn conditioning_latency_is_scoped_to_the_validated_input_format() {
        let (mut core, mut joc) = fixture();
        assert_eq!(processing_latency_samples(&core, &joc), 1217);
        for config in [0, 1, 2, 4, 5] {
            joc.downmix_config = config;
            assert_eq!(processing_latency_samples(&core, &joc), 577);
        }
        joc.downmix_config = 3;
        core.sample_rate = 44_100;
        assert_eq!(processing_latency_samples(&core, &joc), 577);
        core.sample_rate = 48_000;
        joc.channel_count = 7;
        assert_eq!(processing_latency_samples(&core, &joc), 577);
        joc.channel_count = 5;
        core.fullband_channels.push(vec![0.0; 64]);
        assert_eq!(processing_latency_samples(&core, &joc), 577);
    }
    #[test]
    fn conditioned_sparse_accumulates_channel_and_scalar_and_zeros_unselected_cells() {
        for table in [0u8, 1] {
            let object = JocObject {
                active: true,
                bands_index: Some(1),
                bands: 3,
                sparse_coded: true,
                quantization_table: Some(table),
                steep_slope: false,
                data_points: 2,
                timeslot_offsets: vec![],
                data: Some(JocObjectData::Sparse {
                    channel_indices: vec![vec![1, 1, 1], vec![1, 4, 4]],
                    vectors: vec![vec![4, 5, 6], vec![7, 8, 9]],
                }),
            };
            let mut matrix = [vec![[99.0; 64]; 5], vec![[99.0; 64]; 5]];
            let mut offsets = [0; 2];
            decode_parameter_points(&mut matrix, &mut offsets, &object, 5, true, false).unwrap();
            let extra = if table == 0 { 0.0 } else { 2.0 };
            let step = 820.0 / (4096.0 * (1 + table) as f32);
            let selected = [[1, 2, 3], [1, 0, 4]];
            let values = [
                [6.0 + extra, 11.0 + extra, 17.0 + extra],
                [9.0 + extra, 17.0 + extra, 26.0 + extra],
            ];
            for point in 0..2 {
                for band in 0..3 {
                    for channel in 0..5 {
                        let expected = if channel == selected[point][band] {
                            values[point][band] * step
                        } else {
                            0.0
                        };
                        assert!((matrix[point][channel][band] - expected).abs() < 1e-6);
                    }
                }
            }
        }
    }
    #[test]
    fn sparse_comparison_restarts_only_at_an_input_switch() {
        for table in [0u8, 1] {
            let mut object = fixture().1.objects.remove(0);
            object.bands_index = Some(1);
            object.bands = 3;
            object.sparse_coded = true;
            object.quantization_table = Some(table);
            object.data = Some(JocObjectData::Sparse {
                // Input 3, then input 4, then input 4 again (zero delta).
                channel_indices: vec![vec![3, 1, 0]],
                vectors: vec![vec![1, 1, 1]],
            });
            let mut original = [vec![[0.;64];5], vec![[0.;64];5]];
            let mut alternate = original.clone();
            let mut offsets = [0;2];
            decode_parameter_points(&mut original, &mut offsets, &object, 5, true, false).unwrap();
            decode_parameter_points(&mut alternate, &mut offsets, &object, 5, true, true).unwrap();
            // Independent quantized expectations: coarse 51,52,53 vs 51,51,52;
            // fine 101,102,103 vs 101,101,102. Unselected cells stay zero.
            let base = if table == 0 { 3. } else { 5. };
            let step = 820. / (4096. * (1 + table) as f32);
            for (band, selected) in [3,4,4].into_iter().enumerate() {
                for channel in 0..5 {
                    let expected_original = if channel == selected { (base + band as f32)*step } else { 0. };
                    let expected_alternate = if channel == selected { (base + if band == 2 { 1. } else { 0. })*step } else { 0. };
                    assert_eq!(original[0][channel][band], expected_original);
                    assert_eq!(alternate[0][channel][band], expected_alternate);
                }
            }
        }
    }

    #[test]
    fn live_sparse_switch_keeps_dense_audio_delay_and_clock_history() {
        let (core, mut joc) = fixture();
        let mut original = JocObjectDecoderState::default();
        let mut switched = JocObjectDecoderState::default();
        assert!(!switched.sparse_predictor_restart());
        for seq in 1..70 {
            joc.sequence_counter = seq;
            if seq == 31 { switched.set_sparse_predictor_restart(true); }
            if seq == 45 { switched.set_sparse_predictor_restart(true); } // idempotent
            if seq == 55 { switched.set_sparse_predictor_restart(false); }
            assert_eq!(original.decode_frame(&core, &joc).unwrap(), switched.decode_frame(&core, &joc).unwrap());
            assert_eq!(original.last_frame_matrices(), switched.last_frame_matrices());
            let mut a = core.clone(); let mut b = core.clone();
            original.delay_core_frame(&mut a); switched.delay_core_frame(&mut b);
            assert_eq!(a, b);
        }
        switched.set_sparse_predictor_restart(true);
        switched.reset();
        assert!(switched.sparse_predictor_restart(), "reset clears signal history, not the chosen policy");
    }
    #[test]
    fn companion_delay_tracks_latency_and_clears_on_policy_switch() {
        let (core, _) = fixture();
        let mut delay = CoreDelayState::default();
        let mut out = Vec::new();
        for _ in 0..24 {
            let mut block = core.clone();
            delay.process(&mut block, 1217);
            assert_eq!(
                block.fullband_channels[0],
                *block.lfe_channel.as_ref().unwrap()
            );
            out.extend(block.fullband_channels[0].iter().copied());
        }
        assert!(out[..1217].iter().all(|v| *v == 0.0));
        assert_eq!(out[1217], 1.0);
        let mut switched = core;
        delay.process(&mut switched, 577);
        assert!(switched.fullband_channels[0].iter().all(|v| *v == 0.0));
    }
    #[test]
    fn decoder_reset_and_sequence_gap_drop_conditioning_history() {
        for explicit_reset in [false, true] {
            let (core, mut joc) = fixture();
            let mut used = JocObjectDecoderState::default();
            for seq in 1..40 {
                joc.sequence_counter = seq;
                used.decode_frame(&core, &joc).unwrap();
                let mut companion = core.clone();
                used.delay_core_frame(&mut companion);
            }
            if explicit_reset {
                used.reset();
            }
            let mut fresh = JocObjectDecoderState::default();
            for seq in 1..30 {
                joc.sequence_counter = seq;
                let a = used.decode_frame(&core, &joc).unwrap();
                let b = fresh.decode_frame(&core, &joc).unwrap();
                assert_eq!(a, b);
                let mut a = core.clone();
                let mut b = core.clone();
                used.delay_core_frame(&mut a);
                fresh.delay_core_frame(&mut b);
                assert_eq!(a.fullband_channels, b.fullband_channels);
                assert_eq!(a.lfe_channel, b.lfe_channel);
            }
        }
    }
    #[test]
    fn dense_matrix_arithmetic_is_identical_in_both_policies() {
        let (_, joc) = fixture();
        let mut a = JocObjectDecoderState::default();
        let mut b = JocObjectDecoderState::default();
        a.reconfigure(5, 1);
        b.reconfigure(5, 1);
        a.build_frame_matrices(&joc, 1, false).unwrap();
        b.build_frame_matrices(&joc, 1, true).unwrap();
        assert_eq!(a.last_frame_matrices, b.last_frame_matrices);
    }
}
