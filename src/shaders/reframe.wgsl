// Perspective sampling shares the CPU renderer's right/up/forward convention.
struct Parameters {
    view_rotation: mat4x4<f32>,
    lens_rotation_0: mat4x4<f32>,
    lens_rotation_1: mat4x4<f32>,
    dimensions: vec4<u32>, // source width,height,output width,height
    settings: vec4<u32>, // packed pair, LUT samples per lens, unused, unused
    projection: vec4<f32>, // tan(horizontal FOV/2), aspect, seam radians, unused
    lens_0: vec4<f32>, // normalized center x,y, maximum valid scene angle, unused
    lens_1: vec4<f32>,
    mei_0: vec4<f32>, // focal x,y,xi,enabled
    distortion_0: vec4<f32>, // k1,k2,k3,p1
    tangential_0: vec4<f32>, // p2,unused,unused,unused
    mei_1: vec4<f32>,
    distortion_1: vec4<f32>,
    tangential_1: vec4<f32>,
};
@group(0) @binding(0) var source_image: texture_2d<u32>;
@group(0) @binding(1) var<uniform> params: Parameters;
// x is normalized radius for equidistant lenses, post-distortion scale for Mei.
// y is the angle passed to the stored reference geometry in both modes.
@group(0) @binding(2) var<storage, read> radial_lut: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> output_pixels: array<u32>;

const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;

fn source_texel(x: i32, y: i32, left: i32, width: i32, wrap: bool) -> vec3<f32> {
    var column = clamp(x, left, left + width - 1);
    if wrap { column = ((x % width) + width) % width; }
    let row = clamp(y, 0, i32(params.dimensions.y) - 1);
    return vec3<f32>(textureLoad(source_image, vec2<i32>(column, row), 0).rgb);
}

fn bilinear(x: f32, y: f32, left: i32, width: i32, wrap: bool) -> vec3<f32> {
    let ix = i32(floor(x));
    let iy = i32(floor(y));
    let tx = x - floor(x);
    let ty = y - floor(y);
    let top = mix(source_texel(ix, iy, left, width, wrap), source_texel(ix + 1, iy, left, width, wrap), tx);
    let bottom = mix(source_texel(ix, iy + 1, left, width, wrap), source_texel(ix + 1, iy + 1, left, width, wrap), tx);
    return mix(top, bottom, ty);
}

fn projection_at(lens: u32, theta: f32) -> vec2<f32> {
    let last = params.settings.y - 1u;
    let position = clamp(theta / PI, 0.0, 1.0) * f32(last);
    let before = min(u32(floor(position)), last - 1u);
    let first = radial_lut[lens * params.settings.y + before];
    let second = radial_lut[lens * params.settings.y + before + 1u];
    if first.y < 0.0 || second.y < 0.0 { return vec2<f32>(-1.0); }
    var result = mix(first, second, position - f32(before));
    if first.x < 0.0 || second.x < 0.0 { result.x = -1.0; }
    return result;
}

fn stitch(direction: vec3<f32>) -> vec3<f32> {
    let tile_width = i32(params.dimensions.x / 2u);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var index = 0u; index < 2u; index += 1u) {
        var rotation = params.lens_rotation_0;
        var lens = params.lens_0;
        var mei = params.mei_0;
        var distortion = params.distortion_0;
        var p2 = params.tangential_0.x;
        if index == 1u {
            rotation = params.lens_rotation_1; lens = params.lens_1;
            mei = params.mei_1; distortion = params.distortion_1; p2 = params.tangential_1.x;
        }
        let local = (rotation * vec4<f32>(direction, 0.0)).xyz;
        // Preserve the transverse component even when z rounds to 1. On
        // high-resolution tiles small acos errors shift the sampled image.
        let lateral = length(local.xy);
        let theta = atan2(lateral, local.z);
        if theta > lens.z { continue; }
        let projection = projection_at(index, theta);
        if projection.x < 0.0 || projection.y < 0.0 { continue; }
        var point = lens.xy;
        if mei.w > 0.5 {
            let depth = cos(projection.y) + mei.z;
            if depth <= 1e-9 { continue; }
            var plane = vec2<f32>(0.0);
            if lateral > 1e-12 { plane = vec2<f32>(local.x, -local.y) * (sin(projection.y) / (depth * lateral)); }
            let r2 = dot(plane, plane);
            let radial = 1.0 + r2 * (distortion.x + r2 * (distortion.y + r2 * distortion.z));
            let xy = plane.x * plane.y;
            let distorted = vec2<f32>(
                plane.x * radial + 2.0 * distortion.w * xy + p2 * (r2 + 2.0 * plane.x * plane.x),
                plane.y * radial + distortion.w * (r2 + 2.0 * plane.y * plane.y) + 2.0 * p2 * xy);
            // Apply the cover radius scale after Brown distortion and focal
            // projection, about the unchanged optical center.
            point += mei.xy * distorted * projection.x;
        } else {
            var factor = 0.0;
            if lateral > 1e-12 { factor = projection.x / lateral; }
            point += vec2<f32>(local.x, -local.y) * factor;
        }
        // Positive bounds also reject NaN, matching Rust RangeInclusive::contains.
        if !all(point >= vec2<f32>(0.0)) || !all(point <= vec2<f32>(1.0)) { continue; }
        let weight = 1.0 - smoothstep(PI * 0.5 - params.projection.z * 0.5, PI * 0.5 + params.projection.z * 0.5, theta);
        if weight <= 0.0 { continue; }
        let left = i32(index) * tile_width;
        let color = bilinear(point.x * f32(tile_width) - 0.5 + f32(left), point.y * f32(params.dimensions.y) - 0.5, left, tile_width, false);
        sum += weight * color;
        total += weight;
    }
    if total > 1e-12 { return sum / total; }
    return vec3<f32>(0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.dimensions.z || id.y >= params.dimensions.w { return; }
    let point = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(params.dimensions.zw);
    let view_ray = normalize(vec3<f32>((2.0 * point.x - 1.0) * params.projection.x, (1.0 - 2.0 * point.y) * params.projection.x / params.projection.y, 1.0));
    let direction = (params.view_rotation * vec4<f32>(view_ray, 0.0)).xyz;
    var color = vec3<f32>(0.0);
    if params.settings.x != 0u {
        color = stitch(direction);
    } else {
        let x = (atan2(direction.x, direction.z) / TAU + 0.5) * f32(params.dimensions.x) - 0.5;
        let y = (0.5 - asin(clamp(direction.y, -1.0, 1.0)) / PI) * f32(params.dimensions.y) - 0.5;
        color = bilinear(x, y, 0, i32(params.dimensions.x), true);
    }
    // The buffer is tightly packed, independent of texture-copy row alignment.
    let rgb = vec3<u32>(floor(clamp(color, vec3<f32>(0.0), vec3<f32>(255.0)) + vec3<f32>(0.5)));
    output_pixels[id.y * params.dimensions.z + id.x] = rgb.x | (rgb.y << 8u) | (rgb.z << 16u) | (255u << 24u);
}
