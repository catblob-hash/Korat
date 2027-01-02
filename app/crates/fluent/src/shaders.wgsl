// Everything on screen is one of a few instanced quads. Colours are authored and blended in gamma space,
// because that is the space Fluent's translucent design tokens are specified in.

struct Globals {
    viewport: vec2f,
    text_gamma: f32,
    noise_alpha: f32,
    mica_base: vec4f,
    mica_tint_a: vec4f,
    mica_tint_b: vec4f,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var mask_atlas: texture_2d<f32>;
@group(0) @binding(2) var color_atlas: texture_2d<f32>;

fn to_clip(p: vec2f) -> vec4f {
    return vec4f(p.x / globals.viewport.x * 2.0 - 1.0, 1.0 - p.y / globals.viewport.y * 2.0, 0.0, 1.0);
}

fn corner(vi: u32) -> vec2f {
    return vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u));
}

// Cheap, stable screen-space noise: enough to dither gradients and give materials their grain.
fn noise(p: vec2f) -> f32 {
    let q = fract(p * vec2f(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

// ------------------------------------------------------------------------------- shapes

const KIND_RECT: u32 = 0u;
const KIND_ARC: u32 = 2u;
const KIND_LINE: u32 = 3u;
const KIND_ACRYLIC: u32 = 4u;
const KIND_FADED: u32 = 5u;

struct RectIn {
    @builtin(vertex_index) vi: u32,
    @location(0) rect: vec4f,
    @location(1) clip: vec4f,
    @location(2) radii: vec4f,
    @location(3) fill: vec4f,
    @location(4) fill2: vec4f,
    @location(5) border: vec4f,
    @location(6) border2: vec4f,
    @location(7) params: vec4f, // border width or stroke width (a faded line: whether it runs down), unused, kind, unused
};

// Nothing here differs over a box, so nothing is interpolated: where in the box a pixel is follows from where it is.
struct RectOut {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) box: vec4f, // centre, half its size
    @location(1) @interpolate(flat) radii: vec4f,
    @location(2) @interpolate(flat) fill: vec4f,
    @location(3) @interpolate(flat) fill2: vec4f,
    @location(4) @interpolate(flat) border: vec4f,
    @location(5) @interpolate(flat) border2: vec4f,
    @location(6) @interpolate(flat) stroke: f32,
    @location(7) @interpolate(flat) kind: u32,
    @location(8) @interpolate(flat) inner: vec2f, // so far from the centre there is nothing but the fill
};

// A box that is one colour from edge to edge: most of what there is, and of the pixels shaded.
const PLAIN: u32 = 100u;

@vertex
fn rect_vs(in: RectIn) -> RectOut {
    let half_size = in.rect.zw * 0.5;
    let center = in.rect.xy + half_size;
    let kind = u32(in.params.z);
    let radius = max(max(in.radii.x, in.radii.y), max(in.radii.z, in.radii.w));
    let one_fill = kind == KIND_RECT && all(in.fill == in.fill2);
    let plain = one_fill && radius <= 0.0 && in.params.x <= 0.0;

    // Grow the quad so that antialiasing has pixels to land on. (A box without corners is on whole pixels: it has no use for them.)
    let grow = select(1.0, 0.0, plain || kind == KIND_FADED);
    let c = corner(in.vi) * 2.0 - 1.0;
    var p = center + c * (half_size + grow);
    // Clamping the quad instead of discarding in the fragment shader means clipped pixels never run at all.
    p = clamp(p, in.clip.xy, in.clip.zw);

    var out: RectOut;
    out.position = to_clip(p);
    out.box = vec4f(center, half_size);
    out.radii = in.radii;
    out.fill = in.fill;
    out.fill2 = in.fill2;
    out.border = in.border;
    out.border2 = in.border2;
    out.stroke = in.params.x;
    out.kind = select(kind, PLAIN, plain);
    // As far in as a corner's arc comes along the diagonal, the stroke, and a pixel for the antialiased edge.
    out.inner = select(vec2f(-1.0), half_size - radius * 0.2929 - in.params.x - 1.0, one_fill && radius <= min(half_size.x, half_size.y));
    return out;
}

fn sd_round_rect(p: vec2f, half_size: vec2f, radii: vec4f) -> f32 {
    // radii: top-left, top-right, bottom-right, bottom-left
    var r = radii.x;
    if p.x > 0.0 && p.y < 0.0 {
        r = radii.y;
    } else if p.x > 0.0 && p.y > 0.0 {
        r = radii.z;
    } else if p.x < 0.0 && p.y > 0.0 {
        r = radii.w;
    }
    let q = abs(p) - half_size + r;
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2f(0.0))) - r;
}

fn premul(c: vec4f) -> vec4f {
    return vec4f(c.rgb * c.a, c.a);
}

// How much of a pixel `d` inside an edge is.
fn cover(d: f32) -> f32 {
    return clamp(0.5 - d, 0.0, 1.0);
}

@fragment
fn rect_fs(in: RectOut) -> @location(0) vec4f {
    if in.kind == PLAIN {
        return premul(in.fill);
    }
    let local = in.position.xy - in.box.xy;
    if all(abs(local) < in.inner) {
        return premul(in.fill);
    }
    let half_size = in.box.zw;

    if in.kind == KIND_FADED {
        let along = select(local.x, local.y, in.stroke > 0.0);
        let reach = select(half_size.x, half_size.y, in.stroke > 0.0);
        let from_start = ceil((along + reach + in.radii.z) / in.radii.x) - 1.0;
        let from_end = floor((reach - along + in.radii.w) / in.radii.x);
        let k = max(min(from_start, from_end), 0.0);
        if k >= in.radii.y {
            return premul(in.fill);
        }
        let i = u32(k);
        var strong = in.fill2;
        if i >= 8u {
            strong = in.border2;
        } else if i >= 4u {
            strong = in.border;
        }
        return premul(vec4f(in.fill.rgb, strong[i & 3u]));
    }

    if in.kind == KIND_LINE {
        // A capsule from (radii.xy) to (radii.zw), in the same local space as `local`.
        let a = in.radii.xy;
        let b = in.radii.zw;
        let pa = local - a;
        let ba = b - a;
        let t = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
        let d = length(pa - ba * t) - in.stroke * 0.5;
        return premul(in.fill) * cover(d);
    }

    if in.kind == KIND_ARC {
        // radii.x = start angle, radii.y = sweep, both in radians, clockwise from 12 o'clock.
        let radius = min(half_size.x, half_size.y) - in.stroke * 0.5;
        let thickness = in.stroke * 0.5;
        let d_ring = abs(length(local) - radius) - thickness;
        let tau = 6.28318530718;
        let angle = fract((atan2(local.x, -local.y) - in.radii.x) / tau) * tau;
        var alpha = cover(d_ring);
        if angle > in.radii.y {
            // Round end caps, measured from the nearer end of the arc.
            let end0 = vec2f(sin(in.radii.x), -cos(in.radii.x)) * radius;
            let end1 = vec2f(sin(in.radii.x + in.radii.y), -cos(in.radii.x + in.radii.y)) * radius;
            let d_cap = min(length(local - end0), length(local - end1)) - thickness;
            alpha = cover(d_cap);
        }
        return premul(in.fill) * alpha;
    }

    let d = sd_round_rect(local, half_size, in.radii);

    let v = clamp((local.y + half_size.y) / max(half_size.y * 2.0, 1.0), 0.0, 1.0);
    var fill = mix(in.fill, in.fill2, v);
    if in.kind == KIND_ACRYLIC {
        fill = vec4f(fill.rgb + (noise(in.position.xy) - 0.5) * globals.noise_alpha * 2.0, fill.a);
    }
    var color = premul(fill);

    let bw = in.stroke;
    if bw > 0.0 {
        // The stroke's colour runs down the shape, which is how Fluent controls get their lit top edge.
        let edge = mix(in.border, in.border2, step(half_size.y * 2.0 - bw - 0.5, local.y + half_size.y));
        let inner = cover(d + bw);
        // Stroke over fill, with the stroke only outside `inner`.
        let stroke_alpha = (1.0 - inner) * edge.a;
        color = premul(vec4f(edge.rgb, stroke_alpha)) + color * (1.0 - stroke_alpha);
    }
    return color * cover(d);
}

// ------------------------------------------------------------------------------- glyphs

struct GlyphIn {
    @builtin(vertex_index) vi: u32,
    @location(0) pos: vec2f,
    @location(1) size_uv: vec4u,
    @location(2) color: vec4f,
    @location(3) clip: vec4i,
    @location(4) flags: u32,
};

struct GlyphOut {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) texel: vec2f, // from a pixel to its texel
    @location(1) @interpolate(flat) color: vec4f,
    @location(2) @interpolate(flat) flags: u32,
};

@vertex
fn glyph_vs(in: GlyphIn) -> GlyphOut {
    let size = vec2f(f32(in.size_uv.x), f32(in.size_uv.y));
    let uv0 = vec2f(f32(in.size_uv.z), f32(in.size_uv.w));
    let p = in.pos + corner(in.vi) * size;
    let q = clamp(p, vec2f(in.clip.xy), vec2f(in.clip.zw));
    var out: GlyphOut;
    out.position = to_clip(q);
    out.texel = uv0 - in.pos;
    out.color = in.color;
    out.flags = in.flags;
    return out;
}

@fragment
fn glyph_fs(in: GlyphOut) -> @location(0) vec4f {
    // Glyphs sit on whole pixels, so an exact texel fetch is both correct and faster than a sampler.
    let texel = vec2i(in.position.xy + in.texel);
    if (in.flags & 1u) != 0u {
        // Colour bitmaps come with straight alpha, and blending here is premultiplied.
        let c = textureLoad(color_atlas, texel, 0);
        return vec4f(c.rgb * c.a, c.a) * in.color.a;
    }
    let coverage = pow(textureLoad(mask_atlas, texel, 0).r, globals.text_gamma);
    return vec4f(in.color.rgb * in.color.a, in.color.a) * coverage;
}

// ------------------------------------------------------------------------------- images

struct ImageUniform {
    rect: vec4f,
    clip: vec4f,
    uv: vec4f,
    radius_opacity: vec4f,
};

@group(1) @binding(0) var image_tex: texture_2d<f32>;
@group(1) @binding(1) var image_sampler: sampler;

struct ImageIn {
    @builtin(vertex_index) vi: u32,
    @location(0) rect: vec4f,
    @location(1) clip: vec4f,
    @location(2) uv: vec4f,
    @location(3) radii: vec4f,
    @location(4) opacity: vec4f, // how solid; for a mask, the width of the line along its edge and how solid the edge is
};

struct ImageOut {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) box: vec4f, // centre, half its size
    @location(1) uv: vec2f,
    @location(2) @interpolate(flat) radii: vec4f,
    @location(3) @interpolate(flat) opacity: f32,
    @location(4) @interpolate(flat) edge: vec3f, // the line's width in the image's coordinates, how solid the edge is (0: no line)
};

@vertex
fn image_vs(in: ImageIn) -> ImageOut {
    let half_size = in.rect.zw * 0.5;
    let center = in.rect.xy + half_size;
    let c = corner(in.vi);
    let p = clamp(in.rect.xy + c * in.rect.zw, in.clip.xy, in.clip.zw);
    let t = (p - in.rect.xy) / max(in.rect.zw, vec2f(1.0));
    var out: ImageOut;
    out.position = to_clip(p);
    out.box = vec4f(center, half_size);
    out.uv = in.uv.xy + t * in.uv.zw;
    out.radii = in.radii;
    out.opacity = in.opacity.x;
    out.edge = vec3f(in.opacity.y * in.uv.zw / max(in.rect.zw, vec2f(1.0)), in.opacity.z);
    return out;
}

// How solid a mask is; there is none of it past its image's edges.
fn solid(uv: vec2f) -> f32 {
    let there = all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0));
    return select(0.0, textureSampleLevel(image_tex, image_sampler, uv, 0.0).a, there);
}

@fragment
fn image_fs(in: ImageOut) -> @location(0) vec4f {
    var c = textureSample(image_tex, image_sampler, in.uv);
    if in.edge.z > 0.0 {
        // A mask over a picture: a light line along its edge inside and a dark one outside, as wide whatever its size, so that one of the
        // two shows on any picture.
        var least = 1.0;
        var most = 0.0;
        for (var i = 0u; i < 8u; i++) {
            let a = f32(i) * 0.785398;
            let near = solid(in.uv + vec2f(cos(a), sin(a)) * in.edge.xy);
            least = min(least, near);
            most = max(most, near);
        }
        if c.a >= in.edge.z && least < in.edge.z {
            c = vec4f(1.0, 1.0, 1.0, 0.95);
        } else if c.a < in.edge.z && most >= in.edge.z {
            c = vec4f(0.0, 0.0, 0.0, 0.6);
        }
    }
    let d = sd_round_rect(in.position.xy - in.box.xy, in.box.zw, in.radii);
    let a = cover(d) * in.opacity;
    return vec4f(c.rgb * c.a, c.a) * a;
}

// ------------------------------------------------------------------------------- Mica backdrop

struct MicaOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn mica_vs(@builtin(vertex_index) vi: u32) -> MicaOut {
    let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: MicaOut;
    out.position = vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    out.uv = p;
    return out;
}

// What Mica really is: a base colour with a heavily blurred, desaturated hint of what lies behind it. A
// window cannot see the desktop from here, so two soft tints stand in for the wallpaper's colour.
@fragment
fn mica_fs(in: MicaOut) -> @location(0) vec4f {
    let aspect = globals.viewport.x / max(globals.viewport.y, 1.0);
    let p = vec2f(in.uv.x * aspect, in.uv.y);
    let a = smoothstep(1.25, 0.0, distance(p, vec2f(0.15 * aspect, -0.05)));
    let b = smoothstep(1.4, 0.0, distance(p, vec2f(0.95 * aspect, 1.1)));
    var c = globals.mica_base.rgb;
    c = mix(c, globals.mica_tint_a.rgb, a * globals.mica_tint_a.a);
    c = mix(c, globals.mica_tint_b.rgb, b * globals.mica_tint_b.a);
    c += (noise(in.position.xy) - 0.5) * globals.noise_alpha;
    return vec4f(c, 1.0);
}
