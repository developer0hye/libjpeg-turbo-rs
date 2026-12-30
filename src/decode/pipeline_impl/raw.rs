use super::Decoder;
use crate::common::error::{JpegError, Result};
use alloc::{format, string::String, vec, vec::Vec};

impl<'a> Decoder<'a> {
    /// Decode the raw component planes one iMCU row at a time, lending each
    /// row to the caller instead of returning whole planes: see
    /// [`crate::RawStripReader`] and the [`crate::api::raw_strips`] module.
    ///
    /// The samples are [`Self::decode_raw`]'s, so a caller can collect them
    /// into buffers it owns, in any layout. On a single-scan Huffman stream
    /// the reader holds one iMCU row of every component rather than the whole
    /// frame.
    ///
    /// # Errors
    ///
    /// Refuses, before decoding anything, a crop region, a scale other than
    /// 1/1, a lossless frame and a precision other than 8, and applies the
    /// decoder's limits and `stop_on_warning` marker check.
    pub fn into_raw_strips(self) -> Result<crate::api::raw_strips::RawStripReader<'a>> {
        crate::api::raw_strips::RawStripReader::new(self)
    }

    /// Decode into YUV planes the caller owns, with this decoder's settings:
    /// its limits, [`Self::set_lenient`], the [`Self::set_stop_on_warning`]
    /// marker check (as in [`Self::decode_raw`], a warning recovered while
    /// decoding is not escalated) and the resync strategy, which applies only
    /// where `decode_raw` consults it (sequential Huffman scans, not lenient
    /// interleaved ones, P4-270). Otherwise identical to
    /// [`crate::yuv::decompress_to_yuv_planes_into`], whose documentation
    /// gives the plane sizes and the checks made before decoding.
    ///
    /// Returns `(width, height, subsampling)`. The warnings a lenient decode
    /// recovers from are dropped; call
    /// [`Self::decode_yuv_planes_into_with_warnings`] to keep them.
    ///
    /// # Errors
    ///
    /// As [`Self::into_raw_strips`], and as
    /// [`crate::yuv::decompress_to_yuv_planes_into`] for the destinations and
    /// for what a decode error leaves in them.
    pub fn decode_yuv_planes_into(
        self,
        planes: &mut [crate::api::yuv::YuvPlaneMut<'_>],
    ) -> Result<(usize, usize, crate::common::types::Subsampling)> {
        self.decode_yuv_planes_into_with_warnings(planes)
            .map(|(info, _warnings)| info)
    }

    /// [`Self::decode_yuv_planes_into`], also returning the warnings the
    /// decode recovered from: those of [`Self::decode_raw_with_warnings`] for
    /// the same stream and settings.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_yuv_planes_into`].
    pub fn decode_yuv_planes_into_with_warnings(
        self,
        planes: &mut [crate::api::yuv::YuvPlaneMut<'_>],
    ) -> Result<(
        (usize, usize, crate::common::types::Subsampling),
        Vec<crate::common::error::DecodeWarning>,
    )> {
        crate::api::yuv::yuv_planes_into(self.into_raw_strips()?, planes)
    }

    /// Decode JPEG to raw downsampled component planes.
    ///
    /// Returns component planes at their native (potentially subsampled)
    /// resolution, without performing color conversion or upsampling.
    /// This matches libjpeg-turbo's `jpeg_read_raw_data()` functionality,
    /// so a lossless frame, which has no such planes, is refused.
    ///
    /// The warnings a lenient decode recovers from are dropped; call
    /// [`Self::decode_raw_with_warnings`] to keep them.
    pub fn decode_raw(self) -> Result<crate::api::raw_data::RawImage> {
        self.decode_raw_scaled_with_warnings(8)
            .map(|(raw, _warnings)| raw)
    }

    /// [`Self::decode_raw`], also returning the warnings the decode recovered
    /// from, as [`Self::decode_image`] returns them in
    /// [`crate::Image::warnings`] for the same stream. In lenient mode
    /// ([`Self::set_lenient`]) that is a `HuffmanError` for each MCU concealed
    /// as grey (up to the cap, then `WarningsSuppressed`); in any mode,
    /// `ExtraneousData` for stray bytes between markers. Without them a caller
    /// decoding leniently cannot tell recovered planes from clean ones. Like
    /// `decode_raw`, it applies no block smoothing (P4-249).
    pub fn decode_raw_with_warnings(
        self,
    ) -> Result<(
        crate::api::raw_data::RawImage,
        Vec<crate::common::error::DecodeWarning>,
    )> {
        let extraneous_bytes: usize = self.metadata.extraneous_bytes;
        let (raw, mut warnings) = self.decode_raw_scaled_with_warnings(8)?;
        if extraneous_bytes != 0 {
            warnings
                .try_reserve(1)
                .map_err(|_| JpegError::AllocationFailed {
                    what: "marker warning",
                    bytes: core::mem::size_of::<crate::common::error::DecodeWarning>() as u64,
                })?;
            warnings.push(crate::common::error::DecodeWarning::ExtraneousData {
                bytes: extraneous_bytes,
            });
        }
        Ok((raw, warnings))
    }

    /// [`Self::decode_raw`] with every component's blocks reconstructed at
    /// `block_size` x `block_size` (1..=16, the scaled IDCTs), also returning
    /// the warnings the entropy decode recovered from — for
    /// `TjHandle::decompress_to_yuv_planes`, which emits planes at the handle's
    /// scaling factor and honours `TJPARAM_STOPONWARNING`. The marker walk's
    /// `ExtraneousData` is not among them: the caller checks it
    /// ([`Self::decode_raw_with_warnings`] adds it).
    ///
    /// One size for every component is what TurboJPEG's raw path uses:
    /// `jpeg_calc_output_dimensions` would give a subsampled component a
    /// larger IDCT only when it is subsampled both ways, and for exactly those
    /// subsamplings (4:2:0, 4:1:0, 2:4) `tj3DecompressToYUVPlanes8` forces it
    /// back to the luma size (`turbojpeg.c:2299-2316`), so the chroma planes
    /// stay subsampled (P4-234).
    pub(crate) fn decode_raw_scaled_with_warnings(
        self,
        block_size: usize,
    ) -> Result<(
        crate::api::raw_data::RawImage,
        Vec<crate::common::error::DecodeWarning>,
    )> {
        self.check_marker_warnings(self.stop_on_warning)?;
        self.check_header_limits()?;
        let frame = &self.metadata.frame;
        // Its scan holds sample differences. With the tables of a DCT file in
        // front of it, it would decode as blocks (P4-353); libjpeg refuses it
        // (`jdapistd.c:698-699`).
        if frame.is_lossless {
            return Err(JpegError::Unsupported(String::from(
                "raw decode of a lossless frame (no DCT blocks)",
            )));
        }
        let width: usize = frame.width as usize;
        let height: usize = frame.height as usize;
        if frame.precision != 8 {
            return Err(JpegError::Unsupported(format!(
                "sample precision {} (only 8-bit supported)",
                frame.precision
            )));
        }
        let num_components: usize = frame.components.len();
        let max_h: usize = frame
            .components
            .iter()
            .map(|c| c.horizontal_sampling as usize)
            .max()
            .unwrap_or(1);
        let max_v: usize = frame
            .components
            .iter()
            .map(|c| c.vertical_sampling as usize)
            .max()
            .unwrap_or(1);
        if !(1..=16).contains(&block_size) {
            return Err(JpegError::Unsupported(format!(
                "raw decode block size {block_size} (1 to 16 supported)"
            )));
        }
        let comp_block_sizes: Vec<usize> = vec![block_size; num_components];
        // At a block size above 8 the planes outgrow the frame (2x at 16), so
        // their spans are checked before any is sized: on a 32-bit target a
        // frame the pixel limit admits can otherwise wrap a plane's length.
        for component in &frame.components {
            crate::common::layout::checked_span(
                &[
                    width.div_ceil(max_h * 8),
                    component.horizontal_sampling as usize,
                    block_size,
                    height.div_ceil(max_v * 8),
                    component.vertical_sampling as usize,
                    block_size,
                ],
                "raw component plane",
            )?;
        }
        let mcu_width: usize = max_h * 8;
        let mcu_height: usize = max_v * 8;
        let mcus_x: usize = width.div_ceil(mcu_width);
        let mcus_y: usize = height.div_ceil(mcu_height);
        let quant_tables: Vec<&crate::common::quant_table::QuantTable> = frame
            .components
            .iter()
            .map(|comp| {
                self.metadata.quant_tables[comp.quant_table_index as usize]
                    .as_ref()
                    .ok_or_else(|| {
                        JpegError::CorruptData(format!(
                            "missing quant table {}",
                            comp.quant_table_index
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let (component_planes, warnings) = if self.metadata.is_arithmetic && frame.is_progressive {
            self.decode_arithmetic_progressive_planes(
                frame,
                &quant_tables,
                num_components,
                mcus_x,
                mcus_y,
                max_h,
                max_v,
                &comp_block_sizes,
            )?
        } else if self.metadata.is_arithmetic {
            self.decode_arithmetic_planes(
                frame,
                &quant_tables,
                num_components,
                mcus_x,
                mcus_y,
                &comp_block_sizes,
            )?
        } else if frame.is_progressive {
            self.decode_progressive_planes(
                frame,
                &quant_tables,
                num_components,
                mcus_x,
                mcus_y,
                max_h,
                max_v,
                &comp_block_sizes,
                false, // raw data decode: no block smoothing
            )?
        } else {
            self.decode_baseline_planes(
                frame,
                &quant_tables,
                num_components,
                mcus_x,
                mcus_y,
                &comp_block_sizes,
            )?
        };
        let mut plane_widths: Vec<usize> = Vec::with_capacity(num_components);
        let mut plane_heights: Vec<usize> = Vec::with_capacity(num_components);
        for (ci, comp) in frame.components.iter().enumerate() {
            plane_widths.push(mcus_x * comp.horizontal_sampling as usize * comp_block_sizes[ci]);
            plane_heights.push(mcus_y * comp.vertical_sampling as usize * comp_block_sizes[ci]);
        }
        Ok((
            crate::api::raw_data::RawImage {
                planes: component_planes,
                plane_widths,
                plane_heights,
                width,
                height,
                num_components,
            },
            warnings,
        ))
    }
}
