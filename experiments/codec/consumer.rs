//! A release consumer built unchanged against each measured revision.
use libjpeg_turbo_rs::*;
use std::{hint::black_box, time::Instant};

fn save(name: &str, data: &[u8]) {
    if let Some(dir) = std::env::var_os("OUTFILES") {
        std::fs::write(std::path::Path::new(&dir).join(name), data).unwrap();
    }
}

trait Output {
    fn write_file(&self, name: &str);
}
impl Output for Vec<u8> {
    fn write_file(&self, name: &str) {
        save(name, self);
    }
}
macro_rules! wide {
    ($sample:ty) => {
        impl Output for Vec<$sample> {
            fn write_file(&self, name: &str) {
                if std::env::var_os("OUTFILES").is_some() {
                    save(
                        name,
                        &self
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    );
                }
            }
        }
    };
}
wide!(i16);
wide!(u16);
fn measure<T: Output>(name: &str, count: usize, f: impl Fn() -> T) {
    black_box(f()).write_file(name);
    let mut times = Vec::with_capacity(count);
    for _ in 0..count {
        let start = Instant::now();
        let output = black_box(f());
        times.push(start.elapsed().as_nanos() as f64 / 1000.);
        drop(output);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{name} {:.1} {:.1} {:.1}",
        times[0],
        times[count / 2],
        times[count - 1]
    );
}

fn main() {
    use PixelFormat::*;
    use Subsampling::*;
    let args: Vec<String> = std::env::args().collect();
    let names = args[1].split(',').collect::<Vec<_>>();
    let count = args[2].parse::<usize>().unwrap();
    let size = &args[3];
    let jpeg = std::fs::read(format!("tests/fixtures/photo_{size}_420.jpg")).unwrap();
    let image = decompress_to(&jpeg, Rgb).unwrap();
    let (w, h) = (image.width, image.height);
    assert_eq!(format!("{w}x{h}"), *size);
    let rgb = &image.data;
    save("rgb.in", rgb);
    save("jpeg.in", &jpeg);
    let base = || {
        Encoder::new(black_box(rgb), w, h, Rgb)
            .quality(85)
            .subsampling(S420)
    };
    for name in names {
        let record = |f: &dyn Fn() -> Vec<u8>| measure(name, count, f);
        if name.starts_with("to_yuv") || name.starts_with("from_yuv") {
            let (direction, layout) = name.split_once("yuv").unwrap();
            let (sub, format) = layout.split_once('_').unwrap();
            let sampling = match sub {
                "420" => S420,
                "422" => S422,
                "444" => S444,
                "411" => S411,
                _ => panic!(),
            };
            let pf = match format {
                "rgb" => Rgb,
                "rgba" => Rgba,
                "bgr" => Bgr,
                "abgr" => Abgr,
                _ => panic!(),
            };
            let data = decompress_to(&jpeg, pf).unwrap().data;
            if direction == "to_" {
                save(&format!("{name}.in"), &data);
                record(&|| yuv::encode_yuv(black_box(&data), w, h, pf, sampling).unwrap());
            } else {
                let planes = yuv::encode_yuv(&data, w, h, pf, sampling).unwrap();
                save(&format!("{name}.in"), &planes);
                record(&|| yuv::decode_yuv(black_box(&planes), w, h, sampling, pf).unwrap());
            }
            continue;
        }
        let sub = if name.contains("444") {
            S444
        } else if name.contains("422") {
            S422
        } else if name.contains("440") {
            S440
        } else if name.contains("411") {
            S411
        } else if name.contains("441") {
            S441
        } else if name.contains("410") {
            S410
        } else if name.contains("24") {
            S24
        } else {
            S420
        };
        if name.starts_with("decnear") || matches!(name, "decfast" | "decfloat") {
            let src = if name.contains("422") {
                std::fs::read(format!("tests/fixtures/photo_{size}_422.jpg")).unwrap()
            } else if name.contains("411") || name.contains("440") {
                base().subsampling(sub).encode().unwrap()
            } else {
                jpeg.clone()
            };
            let format = if name.ends_with("_565") {
                Rgb565
            } else if name.ends_with("_rgba") {
                Rgba
            } else {
                Rgb
            };
            save(&format!("{name}.in"), &src);
            record(&|| {
                let mut d = Decoder::new(black_box(&src)).unwrap();
                d.set_output_format(format);
                d.set_fast_upsample(name != "decfloat");
                if name == "decfast" {
                    d.set_fast_dct(true);
                } else if name == "decfloat" {
                    d.set_dct_method(DctMethod::Float);
                }
                d.decode_image().unwrap().data
            });
            continue;
        }
        if name.starts_with("encprog") || name.starts_with("decprog") {
            let quality = if name.ends_with("q100") { 100 } else { 85 };
            let encode = || {
                base()
                    .quality(quality)
                    .subsampling(sub)
                    .progressive(true)
                    .encode()
                    .unwrap()
            };
            if name.starts_with("enc") {
                record(&encode);
            } else {
                let src = encode();
                save(&format!("{name}.in"), &src);
                record(&|| {
                    let mut d = Decoder::new(black_box(&src)).unwrap();
                    if name == "decproghalf" {
                        d.set_scale(ScalingFactor::try_new(1, 2).unwrap());
                    }
                    d.decode_image().unwrap().data
                });
            }
            continue;
        }
        match name {
            "enc420" | "enc422" | "enc444" | "enc440" | "enc411" | "enc441" | "enc410"
            | "enc24" => record(&|| compress(black_box(rgb), w, h, Rgb, 75, sub).unwrap()),
            "encfast" => record(&|| base().dct_method(DctMethod::IsFast).encode().unwrap()),
            "encopt" | "encopt440" | "encopt411" | "encopt420q100" | "encopt444q100"
            | "encopt420fast" => {
                let quality = if name.ends_with("q100") { 100 } else { 85 };
                record(&|| {
                    let enc = base()
                        .subsampling(sub)
                        .quality(quality)
                        .optimize_huffman(true);
                    if name.ends_with("fast") {
                        enc.dct_method(DctMethod::IsFast)
                    } else {
                        enc
                    }
                    .encode()
                    .unwrap()
                });
            }
            "encar440" | "encar411" | "encarith" | "encarith444" => {
                record(&|| base().subsampling(sub).arithmetic(true).encode().unwrap())
            }
            "encarithprog" => {
                record(&|| base().arithmetic(true).progressive(true).encode().unwrap())
            }
            "encloss" => record(&|| compress_lossless(black_box(rgb), w, h, Rgb).unwrap()),
            "dec420" | "dec444" | "dec422" | "decarith" | "decarithprog" | "decarith444"
            | "decloss" => {
                let src = match name {
                    "decarith" | "decarith444" => {
                        base().subsampling(sub).arithmetic(true).encode().unwrap()
                    }
                    "decarithprog" => base().arithmetic(true).progressive(true).encode().unwrap(),
                    "decloss" => compress_lossless(rgb, w, h, Rgb).unwrap(),
                    _ => std::fs::read(format!("tests/fixtures/photo_{size}_{}.jpg", &name[3..]))
                        .unwrap(),
                };
                save(&format!("{name}.in"), &src);
                record(&|| decompress(black_box(&src)).unwrap().data);
            }
            "enc16" | "dec16" => {
                let values = rgb.iter().map(|&b| u16::from(b) * 257).collect::<Vec<_>>();
                if name == "enc16" {
                    values.write_file("enc16.in");
                    record(&|| compress_16bit(black_box(&values), w, h, 3, 1, 0).unwrap());
                } else {
                    let src = compress_16bit(&values, w, h, 3, 1, 0).unwrap();
                    save("dec16.in", &src);
                    measure(name, count, || {
                        decompress_16bit(black_box(&src)).unwrap().data
                    });
                }
            }
            "enc12" | "dec12" | "enc12_444" | "dec12_444" | "enc12_gray" | "dec12_gray"
            | "enc12_q100" | "dec12_q100" => {
                let quality = if name.ends_with("q100") { 100 } else { 85 };
                let channels = if name.ends_with("gray") { 1 } else { 3 };
                let pixels = if channels == 1 {
                    decompress_to(&jpeg, Grayscale).unwrap().data
                } else {
                    rgb.clone()
                };
                let values = pixels
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| i16::from(b) * 16 + ((i * 17 + i / 19) % 16) as i16)
                    .collect::<Vec<_>>();
                if name.starts_with("enc") {
                    values.write_file(&format!("{name}.in"));
                    record(&|| {
                        compress_12bit(black_box(&values), w, h, channels, quality, sub).unwrap()
                    });
                } else {
                    let src = compress_12bit(&values, w, h, channels, quality, sub).unwrap();
                    save(&format!("{name}.in"), &src);
                    measure(name, count, || {
                        decompress_12bit(black_box(&src)).unwrap().data
                    });
                }
            }
            _ => panic!("unknown case {name}"),
        }
    }
}
