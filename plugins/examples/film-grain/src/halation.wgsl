// Halation: light that went through the film, came back from its base and glows red around what is bright. A blur along the rows, one down the
// columns, and what they give laid over the picture.
@group(0) @binding(0) var<storage, read> picture: array<u32>;
@group(0) @binding(1) var<storage, read_write> glow: array<f32>;
@group(0) @binding(2) var<storage, read_write> into: array<f32>;
@group(0) @binding(3) var<storage, read> how: array<f32>; // width, height, radius, threshold, strength
@group(0) @binding(4) var<storage, read_write> made: array<u32>;

fn light(i: u32) -> f32 {
    let c = unpack4x8unorm(picture[i]);
    return max(dot(c.rgb, vec3f(0.299, 0.587, 0.114)) - how[3], 0.0) / max(1.0 - how[3], 0.001);
}
fn weight(d: f32) -> f32 {
    let s = how[2] / 2.5;
    return exp(-0.5 * d * d / (s * s));
}

@compute @workgroup_size(8, 8) fn rows(@builtin(global_invocation_id) id: vec3u) {
    let w = i32(how[0]); let h = i32(how[1]); let r = i32(how[2]); let at = vec2i(id.xy);
    if at.x >= w || at.y >= h { return; }
    var sum = 0.0; var all = 0.0;
    for (var d = -r; d <= r; d++) {
        let k = weight(f32(d));
        sum += light(u32(at.y * w + clamp(at.x + d, 0, w - 1))) * k;
        all += k;
    }
    glow[at.y * w + at.x] = sum / all;
}

@compute @workgroup_size(8, 8) fn columns(@builtin(global_invocation_id) id: vec3u) {
    let w = i32(how[0]); let h = i32(how[1]); let r = i32(how[2]); let at = vec2i(id.xy);
    if at.x >= w || at.y >= h { return; }
    var sum = 0.0; var all = 0.0;
    for (var d = -r; d <= r; d++) {
        let k = weight(f32(d));
        sum += glow[clamp(at.y + d, 0, h - 1) * w + at.x] * k;
        all += k;
    }
    into[at.y * w + at.x] = sum / all;
}

@compute @workgroup_size(8, 8) fn lay(@builtin(global_invocation_id) id: vec3u) {
    let w = i32(how[0]); let h = i32(how[1]); let at = vec2i(id.xy);
    if at.x >= w || at.y >= h { return; }
    let i = at.y * w + at.x;
    let c = unpack4x8unorm(picture[i]);
    let g = into[i] * how[4] * vec3f(1.0, 0.28, 0.08);
    made[i] = pack4x8unorm(vec4f(1.0 - (1.0 - c.rgb) * (1.0 - clamp(g, vec3f(0.0), vec3f(1.0))), c.a));
}
