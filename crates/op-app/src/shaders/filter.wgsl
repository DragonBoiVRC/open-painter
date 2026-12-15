// open-painter: layer filters. One pass reads a layer's channels and writes the filtered layer.
//
// All textures are premultiplied: (value * coverage, coverage).
//   kind 0: blur along `dir` (a separable gaussian; run once per axis)
//   kind 1: sharpen: `a` is the layer, `b` its blurred copy; out = a + amount * (a - b)
//   kind 2: invert
//   kind 3: levels
//   kind 4: warp (displace by smooth noise)
//   kind 5: threshold
//   kind 6: pixelate (v.x = block size)
//   kind 7: hue / saturation / brightness (v = hue turns, saturation, brightness)
//   kind 8: posterize (v.x = steps); kind 9: brightness / contrast (v.x = brightness, v.y = contrast)
//   kind 10: grayscale (v.x = amount, colours only); kind 11: edge detect (v.x = strength)
//   kind 12: gradient map (colors = low, mid, high); kind 13: color balance (v.xyz = offsets)
//   kind 14: clamp (v = min, max); kind 15: replace color (v.x = tolerance, colors = from, to)
//   kinds 16-18 combine `a`, the layer, with `b`, its blurred copy: high pass, glow, bevel
//   kind 19: slope blur (v = radius, noise scale); kind 20: directional warp (v = amount, scale, dir)

struct Params {
    kind: vec4<u32>,   // x: kind
    v: vec4<f32>,      // blur: radius, dir.x, dir.y | sharpen: amount | levels: black, white, gamma
    colors: array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var a_base: texture_2d<f32>;
@group(0) @binding(2) var a_metal: texture_2d<f32>;
@group(0) @binding(3) var a_rough: texture_2d<f32>;
@group(0) @binding(4) var a_height: texture_2d<f32>;
@group(0) @binding(5) var a_normal: texture_2d<f32>;
@group(0) @binding(6) var b_base: texture_2d<f32>;
@group(0) @binding(7) var b_metal: texture_2d<f32>;
@group(0) @binding(8) var b_rough: texture_2d<f32>;
@group(0) @binding(9) var b_height: texture_2d<f32>;
@group(0) @binding(10) var a_emissive: texture_2d<f32>;
@group(0) @binding(11) var b_emissive: texture_2d<f32>;
@group(0) @binding(12) var a_opacity: texture_2d<f32>;
@group(0) @binding(13) var b_opacity: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let q = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(q * 2.0 - 1.0, 0.0, 1.0);
}

struct Out {
    @location(0) base: vec4<f32>,
    @location(1) metal: vec4<f32>,
    @location(2) rough: vec4<f32>,
    @location(3) height: vec4<f32>,
    @location(4) emissive: vec4<f32>,
    @location(5) opacity: vec4<f32>,
    @location(6) normal: vec4<f32>,
};

fn load(t: texture_2d<f32>, xy: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t));
    return textureLoad(t, clamp(xy, vec2<i32>(0), dims - 1), 0);
}

// Gaussian blur of one texture along `dir`. Wide blurs stride over texels (up to 16 taps each side).
fn blur(t: texture_2d<f32>, xy: vec2<i32>) -> vec4<f32> {
    let radius = max(p.v.x, 0.0);
    if (radius < 0.5) { return load(t, xy); }
    let taps = i32(min(ceil(radius), 16.0));
    let stride = max(radius / 16.0, 1.0);
    let sigma = max(radius * 0.5, 0.5);
    let dir = vec2<f32>(p.v.y, p.v.z);
    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var k = -taps; k <= taps; k++) {
        let d = f32(k) * stride;
        let w = exp(-(d * d) / (2.0 * sigma * sigma));
        sum += w * load(t, xy + vec2<i32>(round(dir * d)));
        wsum += w;
    }
    return sum / wsum;
}

// Posterize and brightness / contrast, for the kinds that map each value on its own.
fn tone(v: f32, kind: u32) -> f32 {
    if (kind == 8u) {
        let n = max(p.v.x, 2.0) - 1.0;
        return floor(clamp(v, 0.0, 1.0) * n + 0.5) / n;
    }
    if (kind == 14u) { return clamp(v, p.v.x, max(p.v.x, p.v.y)); }
    return clamp((v - 0.5) * p.v.y + 0.5 + p.v.x, 0.0, 1.0);
}

fn levels(v: f32) -> f32 {
    let span = max(p.v.y - p.v.x, 1e-4);
    return pow(clamp((v - p.v.x) / span, 0.0, 1.0), 1.0 / max(p.v.z, 0.1));
}

// Apply `f` to the straight (un-premultiplied) value of a premultiplied sample.
fn map_scalar(s: vec4<f32>, kind: u32) -> vec4<f32> {
    let cov = s.g;
    if (cov <= 0.0) { return s; }
    var v = s.r / cov;
    if (kind == 2u) { v = 1.0 - v; } else if (kind >= 8u) { v = tone(v, kind); } else { v = levels(v); }
    return vec4<f32>(v * cov, cov, s.b, s.a);
}

fn map_color(s: vec4<f32>, kind: u32) -> vec4<f32> {
    let cov = s.a;
    if (cov <= 0.0) { return s; }
    var c = s.rgb / cov;
    if (kind == 2u) {
        c = vec3<f32>(1.0) - c;
    } else {
        if (kind >= 8u) {
            c = vec3<f32>(tone(c.r, kind), tone(c.g, kind), tone(c.b, kind));
        } else {
            c = vec3<f32>(levels(c.r), levels(c.g), levels(c.b));
        }
    }
    return vec4<f32>(c * cov, cov);
}

// A smooth value noise in 0..1.
fn hash2(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2<f32>(1.0, 0.0)), u.x), mix(hash2(i + vec2<f32>(0.0, 1.0)), hash2(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

fn threshold(v: f32) -> f32 {
    let half = max(p.v.y * 0.5, 1e-4);
    return smoothstep(p.v.x - half, p.v.x + half, v);
}

fn map_scalar_t(s: vec4<f32>) -> vec4<f32> {
    let cov = s.g;
    if (cov <= 0.0) { return s; }
    return vec4<f32>(threshold(s.r / cov) * cov, cov, s.b, s.a);
}

fn map_color_t(s: vec4<f32>) -> vec4<f32> {
    let cov = s.a;
    if (cov <= 0.0) { return s; }
    let c = s.rgb / cov;
    return vec4<f32>(vec3<f32>(threshold(c.r), threshold(c.g), threshold(c.b)) * cov, cov);
}

fn rgb2hsv(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let d = mx - mn;
    var h = 0.0;
    if (d > 1e-6) {
        if (mx == c.r) { h = ((c.g - c.b) / d) / 6.0; }
        else if (mx == c.g) { h = (2.0 + (c.b - c.r) / d) / 6.0; }
        else { h = (4.0 + (c.r - c.g) / d) / 6.0; }
    }
    return vec3<f32>(fract(h + 1.0), select(0.0, d / mx, mx > 0.0), mx);
}

fn hsv2rgb(c: vec3<f32>) -> vec3<f32> {
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let q = abs(fract(vec3<f32>(c.x) + k) * 6.0 - 3.0);
    return c.z * mix(vec3<f32>(1.0), clamp(q - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}

fn map_hsb(s: vec4<f32>) -> vec4<f32> {
    let cov = s.a;
    if (cov <= 0.0) { return s; }
    var h = rgb2hsv(clamp(s.rgb / cov, vec3<f32>(0.0), vec3<f32>(1.0)));
    h.x = fract(h.x + p.v.x + 1.0);
    h.y = clamp(h.y * p.v.y, 0.0, 1.0);
    h.z = clamp(h.z * p.v.z, 0.0, 1.0);
    return vec4<f32>(hsv2rgb(h) * cov, cov);
}

fn gray(s: vec4<f32>) -> vec4<f32> {
    let cov = s.a;
    if (cov <= 0.0) { return s; }
    let c = s.rgb / cov;
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return vec4<f32>(mix(c, vec3<f32>(l), clamp(p.v.x, 0.0, 1.0)) * cov, cov);
}

fn sv(t: texture_2d<f32>, xy: vec2<i32>, dx: i32, dy: i32) -> f32 {
    let s = load(t, xy + vec2<i32>(dx, dy));
    return select(0.0, s.r / s.g, s.g > 0.0);
}

fn lv(xy: vec2<i32>, dx: i32, dy: i32) -> f32 {
    let s = load(a_base, xy + vec2<i32>(dx, dy));
    return select(0.0, dot(s.rgb / s.a, vec3<f32>(0.2126, 0.7152, 0.0722)), s.a > 0.0);
}

// Sobel gradient of one scalar channel's value, as a new value (coverage kept).
fn edge_scalar(t: texture_2d<f32>, xy: vec2<i32>) -> vec4<f32> {
    let here = load(t, xy);
    if (here.g <= 0.0) { return here; }
    let gx = (sv(t, xy, 1, -1) + 2.0 * sv(t, xy, 1, 0) + sv(t, xy, 1, 1)) - (sv(t, xy, -1, -1) + 2.0 * sv(t, xy, -1, 0) + sv(t, xy, -1, 1));
    let gy = (sv(t, xy, -1, 1) + 2.0 * sv(t, xy, 0, 1) + sv(t, xy, 1, 1)) - (sv(t, xy, -1, -1) + 2.0 * sv(t, xy, 0, -1) + sv(t, xy, 1, -1));
    let e = clamp(length(vec2<f32>(gx, gy)) * p.v.x, 0.0, 1.0);
    return vec4<f32>(e * here.g, here.g, here.b, here.a);
}

fn edge_color(xy: vec2<i32>) -> vec4<f32> {
    let here = load(a_base, xy);
    if (here.a <= 0.0) { return here; }
    let gx = (lv(xy, 1, -1) + 2.0 * lv(xy, 1, 0) + lv(xy, 1, 1)) - (lv(xy, -1, -1) + 2.0 * lv(xy, -1, 0) + lv(xy, -1, 1));
    let gy = (lv(xy, -1, 1) + 2.0 * lv(xy, 0, 1) + lv(xy, 1, 1)) - (lv(xy, -1, -1) + 2.0 * lv(xy, 0, -1) + lv(xy, 1, -1));
    let e = clamp(length(vec2<f32>(gx, gy)) * p.v.x, 0.0, 1.0);
    return vec4<f32>(vec3<f32>(e) * here.a, here.a);
}

// Colours are linear; lightness and colour matching are judged as they look (roughly sRGB).
fn perceptual(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

fn map_rgb(s: vec4<f32>, kind: u32) -> vec4<f32> {
    let cov = s.a;
    if (cov <= 0.0) { return s; }
    var c = s.rgb / cov;
    if (kind == 12u) {
        let l = clamp(dot(perceptual(c), vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0) * 2.0;
        c = select(mix(p.colors[1].rgb, p.colors[2].rgb, l - 1.0), mix(p.colors[0].rgb, p.colors[1].rgb, l), l < 1.0);
    } else if (kind == 13u) {
        c = pow(clamp(perceptual(c) + p.v.xyz * 0.5, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    } else {
        let tol = max(p.v.x, 1e-4);
        let w = 1.0 - smoothstep(tol * 0.5, tol, distance(perceptual(c), p.colors[0].rgb));
        c = mix(c, p.colors[1].rgb, w);
    }
    return vec4<f32>(c * cov, cov);
}

fn high_color(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    if (a.a <= 0.0 || b.a <= 0.0) { return a; }
    return vec4<f32>(clamp(vec3<f32>(0.5) + a.rgb / a.a - b.rgb / b.a, vec3<f32>(0.0), vec3<f32>(1.0)) * a.a, a.a);
}

fn high_scalar(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    if (a.g <= 0.0 || b.g <= 0.0) { return a; }
    return vec4<f32>(clamp(0.5 + a.r / a.g - b.r / b.g, 0.0, 1.0) * a.g, a.g, a.b, a.a);
}

fn glow_color(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let m = max(a, b * p.v.x);
    let cov = min(m.a, 1.0);
    return vec4<f32>(min(m.rgb, vec3<f32>(cov)), cov);
}

fn glow_scalar(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let m = max(a, b * p.v.x);
    let cov = min(m.g, 1.0);
    return vec4<f32>(min(m.r, cov), cov, 0.0, cov);
}

// Height is flat at 0.5; the blurred coverage falls to a half at the edge of the paint.
fn bevel(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    if (a.g <= 0.0) { return a; }
    let ramp = clamp(2.0 * b.g - 1.0, 0.0, 1.0);
    return vec4<f32>((0.5 + (a.r / a.g - 0.5) * ramp) * a.g, a.g, a.b, a.a);
}

fn smear(t: texture_2d<f32>, xy: vec2<i32>, step: vec2<f32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 8; k++) {
        sum += load(t, xy + vec2<i32>(round(step * f32(k))));
    }
    return sum / 8.0;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> Out {
    let xy = vec2<i32>(pos.xy);
    var o: Out;
    let kind = p.kind.x;
    if (kind == 0u) {
        o.base = blur(a_base, xy);
        o.metal = blur(a_metal, xy);
        o.rough = blur(a_rough, xy);
        o.height = blur(a_height, xy);
        o.emissive = blur(a_emissive, xy);
        o.opacity = blur(a_opacity, xy);
    } else if (kind == 1u) {
        let amount = p.v.x;
        o.base = max(load(a_base, xy) + amount * (load(a_base, xy) - load(b_base, xy)), vec4<f32>(0.0));
        o.base = vec4<f32>(min(o.base.rgb, vec3<f32>(o.base.a)), min(o.base.a, 1.0));
        let sm = max(load(a_metal, xy) + amount * (load(a_metal, xy) - load(b_metal, xy)), vec4<f32>(0.0));
        o.metal = vec4<f32>(min(sm.r, sm.g), min(sm.g, 1.0), 0.0, min(sm.g, 1.0));
        let sr = max(load(a_rough, xy) + amount * (load(a_rough, xy) - load(b_rough, xy)), vec4<f32>(0.0));
        o.rough = vec4<f32>(min(sr.r, sr.g), min(sr.g, 1.0), 0.0, min(sr.g, 1.0));
        let sh = max(load(a_height, xy) + amount * (load(a_height, xy) - load(b_height, xy)), vec4<f32>(0.0));
        o.height = vec4<f32>(min(sh.r, sh.g), min(sh.g, 1.0), 0.0, min(sh.g, 1.0));
        let se = max(load(a_emissive, xy) + amount * (load(a_emissive, xy) - load(b_emissive, xy)), vec4<f32>(0.0));
        o.emissive = vec4<f32>(min(se.rgb, vec3<f32>(se.a)), min(se.a, 1.0));
        let so = max(load(a_opacity, xy) + amount * (load(a_opacity, xy) - load(b_opacity, xy)), vec4<f32>(0.0));
        o.opacity = vec4<f32>(min(so.r, so.g), min(so.g, 1.0), 0.0, min(so.g, 1.0));
    } else if (kind == 4u) {
        // Warp: every channel is read from a smoothly shifted place.
        let dims = vec2<f32>(textureDimensions(a_base));
        let np = (vec2<f32>(xy) / dims) * p.v.y;
        let off = (vec2<f32>(vnoise(np), vnoise(np + vec2<f32>(37.7, 91.3))) - vec2<f32>(0.5)) * 2.0 * p.v.x;
        let q = xy + vec2<i32>(round(off));
        o.base = load(a_base, q);
        o.metal = load(a_metal, q);
        o.rough = load(a_rough, q);
        o.height = load(a_height, q);
        o.emissive = load(a_emissive, q);
        o.opacity = load(a_opacity, q);
    } else if (kind == 5u) {
        o.base = map_color_t(load(a_base, xy));
        o.metal = map_scalar_t(load(a_metal, xy));
        o.rough = map_scalar_t(load(a_rough, xy));
        o.height = map_scalar_t(load(a_height, xy));
        o.emissive = map_color_t(load(a_emissive, xy));
        o.opacity = map_scalar_t(load(a_opacity, xy));
    } else if (kind == 6u) {
        let size = max(p.v.x, 1.0);
        let c = vec2<i32>((floor(vec2<f32>(xy) / size) + 0.5) * size);
        o.base = load(a_base, c);
        o.metal = load(a_metal, c);
        o.rough = load(a_rough, c);
        o.height = load(a_height, c);
        o.emissive = load(a_emissive, c);
        o.opacity = load(a_opacity, c);
    } else if (kind == 10u) {
        o.base = gray(load(a_base, xy));
        o.metal = load(a_metal, xy);
        o.rough = load(a_rough, xy);
        o.height = load(a_height, xy);
        o.emissive = gray(load(a_emissive, xy));
        o.opacity = load(a_opacity, xy);
    } else if (kind == 11u) {
        o.base = edge_color(xy);
        o.metal = edge_scalar(a_metal, xy);
        o.rough = edge_scalar(a_rough, xy);
        o.height = edge_scalar(a_height, xy);
        o.emissive = load(a_emissive, xy);
        o.opacity = load(a_opacity, xy);
    } else if (kind == 12u || kind == 13u || kind == 15u) {
        o.base = map_rgb(load(a_base, xy), kind);
        o.metal = load(a_metal, xy);
        o.rough = load(a_rough, xy);
        o.height = load(a_height, xy);
        o.emissive = map_rgb(load(a_emissive, xy), kind);
        o.opacity = load(a_opacity, xy);
    } else if (kind == 16u) {
        o.base = high_color(load(a_base, xy), load(b_base, xy));
        o.metal = high_scalar(load(a_metal, xy), load(b_metal, xy));
        o.rough = high_scalar(load(a_rough, xy), load(b_rough, xy));
        o.height = high_scalar(load(a_height, xy), load(b_height, xy));
        o.emissive = load(a_emissive, xy);
        o.opacity = load(a_opacity, xy);
    } else if (kind == 17u) {
        o.base = glow_color(load(a_base, xy), load(b_base, xy));
        o.metal = glow_scalar(load(a_metal, xy), load(b_metal, xy));
        o.rough = glow_scalar(load(a_rough, xy), load(b_rough, xy));
        o.height = glow_scalar(load(a_height, xy), load(b_height, xy));
        o.emissive = glow_color(load(a_emissive, xy), load(b_emissive, xy));
        o.opacity = glow_scalar(load(a_opacity, xy), load(b_opacity, xy));
    } else if (kind == 18u) {
        o.base = load(a_base, xy);
        o.metal = load(a_metal, xy);
        o.rough = load(a_rough, xy);
        o.height = bevel(load(a_height, xy), load(b_height, xy));
        o.emissive = load(a_emissive, xy);
        o.opacity = load(a_opacity, xy);
    } else if (kind == 19u || kind == 20u) {
        let np = (vec2<f32>(xy) / vec2<f32>(textureDimensions(a_base))) * p.v.y;
        var step: vec2<f32>;
        if (kind == 19u) {
            let e = vec2<f32>(0.05, 0.0);
            let slope = vec2<f32>(vnoise(np + e.xy) - vnoise(np - e.xy), vnoise(np + e.yx) - vnoise(np - e.yx));
            step = slope / max(length(slope), 1e-5) * p.v.x / 7.0;
        } else {
            // One sample at a noisy distance along `dir`, rather than an average.
            step = p.v.zw * vnoise(np) * p.v.x;
        }
        if (kind == 19u) {
            o.base = smear(a_base, xy, step);
            o.metal = smear(a_metal, xy, step);
            o.rough = smear(a_rough, xy, step);
            o.height = smear(a_height, xy, step);
            o.emissive = smear(a_emissive, xy, step);
            o.opacity = smear(a_opacity, xy, step);
        } else {
            let q = xy - vec2<i32>(round(step));
            o.base = load(a_base, q);
            o.metal = load(a_metal, q);
            o.rough = load(a_rough, q);
            o.height = load(a_height, q);
            o.emissive = load(a_emissive, q);
            o.opacity = load(a_opacity, q);
        }
    } else if (kind == 7u) {
        o.base = map_hsb(load(a_base, xy));
        o.metal = load(a_metal, xy);
        o.rough = load(a_rough, xy);
        o.height = load(a_height, xy);
        o.emissive = map_hsb(load(a_emissive, xy));
        o.opacity = load(a_opacity, xy);
    } else {
        o.base = map_color(load(a_base, xy), kind);
        o.metal = map_scalar(load(a_metal, xy), kind);
        o.rough = map_scalar(load(a_rough, xy), kind);
        o.height = map_scalar(load(a_height, xy), kind);
        o.emissive = map_color(load(a_emissive, xy), kind);
        o.opacity = map_scalar(load(a_opacity, xy), kind);
    }
    o.normal = load(a_normal, xy);
    return o;
}
