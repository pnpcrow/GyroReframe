//! Rectify a detected person within the single nearby search image. Nothing
//! outside that image is decoded, rendered or fed back to the detector.
use super::*;

fn bilinear(frame: &RgbFrame, u: f64, v: f64) -> [f32; 3] {
    let x = (u - 0.5).clamp(0., frame.width as f64 - 1.);
    let y = (v - 0.5).clamp(0., frame.height as f64 - 1.);
    let (dx, dy) = (x.fract() as f32, y.fract() as f32);
    let pixel = |x: u32, y: u32, c: usize| {
        frame.data
            [((y.min(frame.height - 1) * frame.width + x.min(frame.width - 1)) * 3) as usize + c]
            as f32
    };
    let (x, y) = (x as u32, y as u32);
    std::array::from_fn(|c| {
        (1. - dy) * ((1. - dx) * pixel(x, y, c) + dx * pixel(x + 1, y, c))
            + dy * ((1. - dx) * pixel(x, y + 1, c) + dx * pixel(x + 1, y + 1, c))
    })
}

/// Express a person-centred perspective plane in the wide detection camera.
/// The initial box comes from a 90 degree 640x480 reference. Scale it by the
/// local projection Jacobian so an off-axis box does not inflate the crop.
pub(super) fn rectify(
    image: &RgbFrame,
    crop: View,
    compensation: DQuat,
    anchor: &Candidate,
    candidate: &Candidate,
) -> Option<RgbFrame> {
    let upright = target_in_view(candidate.target, compensation, View::default());
    let rotation = render::view_rotation(crop).inverse() * render::view_rotation(upright);
    let tangent = (crop.fov.to_radians() * 0.5).tan();
    let focal = image.width as f64 / (2. * tangent);
    let center = rotation * DVec3::Z;
    if center.z <= 0.5 || !image.valid() {
        return None;
    }
    let [l, t, r, b] = anchor.detection.bbox.map(f64::from);
    let half_w = r - l;
    let half_h = (b - t) * 0.75;
    let derivative = |axis: DVec3| {
        let vector = rotation * axis;
        ((vector - center * (vector.z / center.z)) * (focal / center.z)).abs()
    };
    let extent = derivative(DVec3::X) * half_w + derivative(DVec3::Y) * half_h;
    let [left, top, right, bottom] = candidate.detection.bbox.map(f64::from);
    let box_w = (right - left) * image.width as f64;
    let box_h = (bottom - top) * image.height as f64;
    let scale = (box_w * box_h / (4. * extent.x * extent.y)).sqrt();
    if !(0.4..=2.5).contains(&scale) {
        return None;
    }
    let sample = |dx: f64, dy: f64| {
        let ray = rotation * DVec3::new(dx * half_w, dy * half_h, 1.);
        let u = image.width as f64 * 0.5 + focal * ray.x / ray.z;
        let v = image.height as f64 * 0.5 - focal * ray.y / ray.z;
        (ray.z > 0.
            && (0. ..image.width as f64).contains(&u)
            && (0. ..image.height as f64).contains(&v))
        .then(|| bilinear(image, u, v))
    };
    // Register within this detection, using the click's normalized texture
    // as geometry evidence only. No location or identity vote is produced.
    let (template, n) = anchor.alignment_template();
    let mut best = (0.28_f32, scale, 0., 0.);
    for size in [scale * 0.85, scale, scale * 1.15, scale * 1.3] {
        for ox in [-0.24, -0.12, 0., 0.12, 0.24] {
            for oy in [-0.14, 0., 0.14] {
                let (mut sum, mut sq, mut product, mut valid) = (0_f32, 0_f32, 0_f32, 0usize);
                let (mut reference_sum, mut reference_sq) = (0_f32, 0_f32);
                for y in 0..n {
                    let dy = (1. - (2 * y + 1) as f64 / n as f64) * size + oy * scale;
                    for x in 0..n {
                        let dx = ((2 * x + 1) as f64 / n as f64 - 1.) * size + ox * scale;
                        let Some([r, g, b]) = sample(dx, dy) else {
                            continue;
                        };
                        let value = r * 0.2126 + g * 0.7152 + b * 0.0722;
                        sum += value;
                        sq += value * value;
                        let reference = template[y * n + x];
                        reference_sum += reference;
                        reference_sq += reference * reference;
                        product += value * reference;
                        valid += 1;
                    }
                }
                if valid * 100 < n * n * 97 {
                    continue;
                }
                // Missing edge samples break the full template's zero mean.
                let count = valid as f32;
                let variance = sq - sum * sum / count;
                let reference_variance = reference_sq - reference_sum * reference_sum / count;
                if variance <= 9. * count || reference_variance < 1e-6 {
                    continue;
                }
                let corr = (product - sum * reference_sum / count)
                    / (variance * reference_variance).sqrt();
                if corr > best.0 {
                    best = (corr, size, ox * scale, oy * scale);
                }
            }
        }
    }
    let (_, size, ox, oy) = best;
    let mut data = Vec::with_capacity(128 * 256 * 3);
    let mut supported = 0;
    for y in 0..256 {
        let up = (1. - (y as f64 + 0.5) / 128.) * size + oy;
        for x in 0..128 {
            let side = ((x as f64 + 0.5) / 64. - 1.) * size + ox;
            let Some(rgb) = sample(side, up) else {
                data.extend_from_slice(&[114; 3]);
                continue;
            };
            supported += 1;
            data.extend_from_slice(&rgb.map(|v| v.round() as u8));
        }
    }
    (supported >= 128 * 256 * 9 / 10).then_some(RgbFrame {
        width: 128,
        height: 256,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gyro_reframe::detection::Detection;

    #[test]
    fn centered_box_keeps_scale_with_camera_compensation_and_flat_texture() {
        let mut frame = RgbFrame {
            width: 640,
            height: 480,
            data: vec![75; 640 * 480 * 3],
        };
        // Use a flat reference so registration cannot move the crop.
        // Green/blue in the return image then measure its location.
        let crop = View {
            fov: 90.,
            yaw: 37.,
            pitch: -48.,
            roll: 0.,
        };
        let rotation = DQuat::from_euler(glam::EulerRot::YXZ, 0.8, -0.3, 0.9);
        let anchor = Candidate::from_detection(
            &frame,
            &Detection {
                bbox: [0.3, 0.1, 0.7, 0.9],
                class_id: 0,
                confidence: 0.95,
            },
            crop,
            4. / 3.,
            rotation,
        )
        .unwrap();
        for (i, rgb) in frame.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            rgb[1] = (i % 640 / 3) as u8;
            rgb[2] = (i / 640 / 2) as u8;
        }
        let crop_rgb = rectify(&frame, crop, rotation, &anchor, &anchor).unwrap();
        assert_eq!((crop_rgb.width, crop_rgb.height), (128, 256));
        for (actual, expected) in [
            (crop_rgb.data[1], 64u8),
            (crop_rgb.data[2], 24),
            (crop_rgb.data[crop_rgb.data.len() - 2], 149),
            (crop_rgb.data[crop_rgb.data.len() - 1], 215),
        ] {
            assert!(actual.abs_diff(expected) <= 1, "{actual} != {expected}");
        }
        let mut tiny = anchor.clone();
        tiny.detection.bbox = [0.49, 0.45, 0.51, 0.55];
        assert!(rectify(&frame, crop, rotation, &anchor, &tiny).is_none());
        let behind = View {
            yaw: crop.yaw + 180.,
            pitch: -crop.pitch,
            ..crop
        };
        assert!(rectify(&frame, behind, rotation, &anchor, &anchor).is_none());
    }
}
