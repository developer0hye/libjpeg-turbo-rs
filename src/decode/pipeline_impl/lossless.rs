use super::{Decoder, Image};
use crate::common::error::{JpegError, Result};
use crate::common::layout::{checked_span, ImageLayout};
use crate::common::try_alloc::{
    try_clone_opt, try_clone_opt_string, try_clone_saved_markers, try_filled_vec, try_zeroed_bytes,
};
use crate::common::types::{FrameHeader, PixelFormat};
use crate::decode::arithmetic::{ArithDecoder, NUM_ARITH_TBLS};
use crate::decode::lossless::{reconstruct, restart_interval_rows, HuffmanRows};
use alloc::{format, string::ToString, vec::Vec};

impl<'a> Decoder<'a> {
    /// Decode SOF3 or SOF11 directly into packed output. Prediction needs
    /// only two rows of full-width samples, even for 8-bit output.
    pub(super) fn decode_lossless_image(
        &self,
        frame: &FrameHeader,
        width: usize,
        height: usize,
        icc_profile: Option<Vec<u8>>,
        exif_data: Option<Vec<u8>>,
    ) -> Result<Image> {
        let scan = &self.metadata.scan;
        let predictor = scan.spec_start;
        let pt = scan.succ_low;
        if !(1..=7).contains(&predictor) {
            return Err(JpegError::Unsupported(format!(
                "lossless predictor {predictor} (must be 1-7)"
            )));
        }
        let components = frame.components.len();
        let default_format = match components {
            1 => PixelFormat::Grayscale,
            3 => PixelFormat::Rgb,
            _ => {
                return Err(JpegError::Unsupported(format!(
                    "{components} components not yet supported for lossless"
                )))
            }
        };
        let out_format = self.output_format.unwrap_or(default_format);
        let layout = ImageLayout::packed(
            width,
            height,
            out_format.bytes_per_pixel(),
            "lossless output",
        )?;
        let mut warnings = Vec::new();
        let data = if self.metadata.is_arithmetic {
            if scan.components.len() < components {
                return Err(JpegError::CorruptData(format!(
                    "lossless SOS has {} components but frame has {components}",
                    scan.components.len()
                )));
            }
            let entropy = &self.raw_data[self.metadata.entropy_data_offset..];
            let mut arith = ArithDecoder::new(entropy, 0);
            for i in 0..NUM_ARITH_TBLS {
                let (l, u) = self.metadata.arith_dc_params[i];
                arith.set_dc_conditioning(i, l, u);
                arith.set_ac_conditioning(i, self.metadata.arith_ac_params[i]);
            }
            let interval = restart_interval_rows(self.metadata.restart_interval, width)?;
            let mut next_rst = 0;
            collect_rows(layout, components, out_format, pt, |y, row, previous| {
                let restart = interval.is_some_and(|n| y != 0 && y.is_multiple_of(n));
                if restart {
                    arith.restart_lossless(next_rst)?;
                    next_rst = (next_rst + 1) & 7;
                }
                for pixel in row.chunks_exact_mut(components) {
                    for (c, sample) in pixel.iter_mut().enumerate() {
                        let table = usize::from(scan.components[c].dc_table_index);
                        *sample = arith.decode_lossless_difference(c, table)?;
                    }
                }
                reconstruct(
                    row,
                    if restart { None } else { previous },
                    components,
                    predictor,
                    frame.precision,
                    pt,
                );
                Ok(())
            })?
        } else {
            let mut rows = HuffmanRows::new(self.raw_data, &self.metadata)?;
            collect_rows(layout, components, out_format, pt, |y, row, previous| {
                rows.read_row(y, row, previous, self.lenient, &mut warnings)
            })?
        };

        Ok(Image {
            xmp_data: try_clone_opt(&self.metadata.xmp_data, "XMP metadata")?,
            iptc_data: try_clone_opt(&self.metadata.iptc_data, "IPTC metadata")?,
            width,
            height,
            pixel_format: out_format,
            precision: 8,
            data,
            icc_profile,
            exif_data,
            comment: try_clone_opt_string(&self.metadata.comment, "COM comment")?,
            density: self.metadata.density,
            saved_markers: try_clone_saved_markers(&self.metadata.saved_markers)?,
            warnings,
        })
    }
}

fn collect_rows(
    layout: ImageLayout,
    components: usize,
    format: PixelFormat,
    pt: u8,
    mut decode: impl FnMut(usize, &mut [u16], Option<&[u16]>) -> Result<()>,
) -> Result<Vec<u8>> {
    let samples = checked_span(&[layout.width(), components], "lossless sample row")?;
    let mut previous = try_filled_vec(samples, 0u16, "lossless previous row")?;
    let mut current = try_filled_vec(samples, 0u16, "lossless sample row")?;
    let mut data = try_zeroed_bytes(layout.total_bytes(), "lossless output")?;
    for (y, dst) in data.chunks_exact_mut(layout.row_bytes()).enumerate() {
        decode(y, &mut current, (y != 0).then_some(previous.as_slice()))?;
        write_row(&current, dst, components, format, pt)?;
        core::mem::swap(&mut previous, &mut current);
    }
    Ok(data)
}

// C jdlossls.c simple_upscale/noscale shifts by Al and truncates to
// JSAMPLE only after reconstruction. Keep the history unshifted (P4-38).
fn write_row(
    row: &[u16],
    dst: &mut [u8],
    components: usize,
    format: PixelFormat,
    pt: u8,
) -> Result<()> {
    use PixelFormat::*;
    let shift = pt.min(15);
    if matches!((components, format), (1, Grayscale) | (3, Rgb)) {
        for (out, &sample) in dst.iter_mut().zip(row) {
            *out = (sample << shift) as u8;
        }
        return Ok(());
    }
    // Preserve the grayscale expansion offered by this API (P4-64)
    // and the raw RGB interpretation of three-component frames.
    let pixels = row.chunks_exact(components);
    for (src, pixel) in pixels.zip(dst.chunks_exact_mut(format.bytes_per_pixel())) {
        let r = (src[0] << shift) as u8;
        let (g, b) = if components == 1 {
            (r, r)
        } else {
            ((src[1] << shift) as u8, (src[2] << shift) as u8)
        };
        match format {
            Rgb => pixel.copy_from_slice(&[r, g, b]),
            Bgr => pixel.copy_from_slice(&[b, g, r]),
            Rgba | Rgbx => pixel.copy_from_slice(&[r, g, b, 255]),
            Bgra | Bgrx => pixel.copy_from_slice(&[b, g, r, 255]),
            Xrgb | Argb => pixel.copy_from_slice(&[255, r, g, b]),
            Xbgr | Abgr => pixel.copy_from_slice(&[255, b, g, r]),
            Rgb565 => {
                let packed =
                    ((u16::from(r) >> 3) << 11) | ((u16::from(g) >> 2) << 5) | (u16::from(b) >> 3);
                pixel.copy_from_slice(&packed.to_ne_bytes());
            }
            _ => {
                return Err(JpegError::Unsupported(
                    "cannot convert lossless 3-component to requested format".to_string(),
                ))
            }
        }
    }
    Ok(())
}
