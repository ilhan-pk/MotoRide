struct U {
    vp: mat4x4<f32>,
    fog: vec4<f32>,     // rgb = fog / horizon colour
    params: vec4<f32>,  // x = fog density (0 = UI), y = hidden/grow amount (1 = just spawned), z = time
};
@group(0) @binding(0) var<uniform> u: U;

// sun shadow map + camera (main pipeline only; the sky pipeline uses group 1 bindings 0..2)
struct SH {
    light_vp: mat4x4<f32>,
    cam: vec4<f32>,  // xyz = camera position
    sun: vec4<f32>,  // xyz = direction towards the sun, w = 1 when shadows are on
};
@group(1) @binding(3) var<uniform> sh: SH;
@group(1) @binding(4) var shadow_tex: texture_depth_2d;
@group(1) @binding(5) var shadow_smp: sampler_comparison;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) world: vec3<f32>,
    @location(2) kind: f32,
    @location(3) dist: f32,
    @location(4) lpos: vec3<f32>,
};

@vertex
fn vs_main(@location(0) p: vec3<f32>, @location(1) c: vec3<f32>, @location(2) k: f32) -> VOut {
    var o: VOut;
    let q = vec3<f32>(p.x, p.y - u.params.y * 28.0, p.z);
    o.pos = u.vp * vec4<f32>(q, 1.0);
    o.color = c;
    o.world = p;
    o.kind = k;
    o.dist = o.pos.w;
    o.lpos = (sh.light_vp * vec4<f32>(p, 1.0)).xyz;
    return o;
}

// depth-only pass from the sun
@vertex
fn vs_shadow(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
    return u.vp * vec4<f32>(p, 1.0);
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(0.1031, 0.1030));
    q = q + dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}

// value noise on a wrapped lattice (small numbers stay precise far from the origin)
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let i0 = i - 256.0 * floor(i / 256.0);
    let a = hash21(i0);
    let b = hash21(i0 + vec2<f32>(1.0, 0.0));
    let c = hash21(i0 + vec2<f32>(0.0, 1.0));
    let d = hash21(i0 + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

// soft highlight shoulder, a little vibrance, gentle S-curve, teal shadows / warm lights
fn grade(c0: vec3<f32>) -> vec3<f32> {
    var c = max(c0, vec3<f32>(0.0));
    let hi = c > vec3<f32>(0.8);
    c = select(c, vec3<f32>(0.8) + (c - vec3<f32>(0.8)) / (vec3<f32>(1.0) + (c - vec3<f32>(0.8)) * 2.2), hi);
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = mix(vec3<f32>(l), c, 1.07);
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    c = mix(c, c * c * (vec3<f32>(3.0) - 2.0 * c), 0.30);
    let tone = mix(vec3<f32>(0.96, 0.98, 1.05), vec3<f32>(1.06, 1.02, 0.94), smoothstep(0.15, 0.85, l));
    return clamp(c * tone, vec3<f32>(0.0), vec3<f32>(1.0));
}

// soft shadow: four rotated-grid taps, each already a 2x2 hardware PCF
fn shadow_at(l: vec3<f32>) -> f32 {
    let uv = vec2<f32>(l.x * 0.5 + 0.5, 0.5 - l.y * 0.5);
    let d = l.z - 0.0007;
    let t = 1.0 / 2048.0;
    var s = textureSampleCompareLevel(shadow_tex, shadow_smp, uv + vec2<f32>(-0.75, -0.25) * t, d);
    s = s + textureSampleCompareLevel(shadow_tex, shadow_smp, uv + vec2<f32>(0.25, -0.75) * t, d);
    s = s + textureSampleCompareLevel(shadow_tex, shadow_smp, uv + vec2<f32>(0.75, 0.25) * t, d);
    s = s + textureSampleCompareLevel(shadow_tex, shadow_smp, uv + vec2<f32>(-0.25, 0.75) * t, d);
    return s * 0.25;
}

@fragment
fn fs_main(i: VOut) -> @location(0) vec4<f32> {
    var col = i.color;
    let k = i.kind;
    if (k < 0.5) {
        // procedural checkered ground, like the reference video
        let cx = i32(floor(i.world.x / 4.0));
        let cz = i32(floor(i.world.z / 4.0));
        let chk = f32((cx + cz) & 1);
        col = mix(vec3<f32>(0.42, 0.44, 0.48), vec3<f32>(0.50, 0.52, 0.56), chk);
    } else if (k > 1.5) {
        // surface detail, faded out with distance (no shimmer far away)
        let xz = i.world.xz;
        let near = 1.0 - smoothstep(35.0, 190.0, i.dist);
        if (k < 2.5) {
            // ground: large patches + medium + fine grain
            let n1 = vnoise(xz * 0.07);
            let n2 = vnoise(xz * 0.9 + 17.0);
            let n3 = vnoise(xz * 4.3 + 5.0);
            let m = (n1 - 0.5) * 0.20 + near * ((n2 - 0.5) * 0.20 + (n3 - 0.5) * 0.16);
            col = col * (1.0 + m);
            col = col + vec3<f32>(0.035, 0.02, -0.01) * (n1 - 0.5) * 2.0;
        } else if (k < 3.5) {
            // asphalt: fine aggregate grain, slow wear patches
            let g = vnoise(xz * 6.0) * 0.6 + vnoise(xz * 17.0) * 0.4;
            let w = vnoise(xz * 0.09);
            col = col * (1.0 + near * (g - 0.5) * 0.20 + (w - 0.5) * 0.06);
        } else {
            // rock: horizontal strata + chipped grain
            let st = sin(i.world.y * 2.6 + vnoise(xz * 0.35) * 6.0);
            let g = vnoise(xz * 2.2 + vec2<f32>(i.world.y * 1.7, 3.0));
            col = col * (1.0 + 0.07 * st + near * (g - 0.5) * 0.16);
        }
    }
    // params.w: 0 = static world, 1 = UI / cockpit (no grade), 2 = separately transformed object (no shadow / haze maths)
    let is_ui = u.params.w > 0.5 && u.params.w < 1.5;
    let is_obj = u.params.w > 1.5;
    var fogc = u.fog.rgb;
    if (u.params.x > 0.0 && !is_obj) {
        // sun shadows near the player, faded out towards the edge of the shadow map
        var sm = 1.0;
        if (sh.sun.w > 0.5) {
            let e = max(abs(i.lpos.x), abs(i.lpos.y));
            if (e < 0.98 && i.lpos.z > 0.0 && i.lpos.z < 1.0) {
                sm = mix(shadow_at(i.lpos), 1.0, smoothstep(0.80, 0.98, e));
            }
        }
        col = col * mix(vec3<f32>(0.52, 0.58, 0.78), vec3<f32>(1.0), sm);
        // warm haze towards the sun
        let vd = normalize(i.world - sh.cam.xyz);
        let sg = pow(max(dot(vd, sh.sun.xyz), 0.0), 5.0);
        fogc = mix(fogc, vec3<f32>(1.0, 0.84, 0.60), sg * 0.5);
    }
    let t = i.dist * u.params.x;
    let f = 1.0 - exp(-t * t);
    let g = max(f, u.params.y);
    var outc = mix(col, fogc, g);
    if (!is_ui) {
        outc = grade(outc);
        outc = outc + (hash21(i.pos.xy) - 0.5) * (1.5 / 255.0);
    }
    return vec4<f32>(outc, 1.0);
}

// ---- sky: 2k equirectangular image ----
struct SkyU {
    inv_vp: mat4x4<f32>,
};
@group(1) @binding(0) var<uniform> sk: SkyU;
@group(1) @binding(1) var sky_tex: texture_2d<f32>;
@group(1) @binding(2) var sky_smp: sampler;

struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) idx: u32) -> SkyOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var o: SkyOut;
    o.pos = vec4<f32>(p[idx], 0.0, 1.0);
    o.ndc = p[idx];
    return o;
}

@fragment
fn fs_sky(i: SkyOut) -> @location(0) vec4<f32> {
    let a = sk.inv_vp * vec4<f32>(i.ndc, 1.0, 1.0);
    let b = sk.inv_vp * vec4<f32>(i.ndc, 0.0, 1.0);
    let dir = normalize(a.xyz / a.w - b.xyz / b.w);
    // sun in the image lines up with the game's light direction
    let az = atan2(dir.x, dir.z) / 6.2831853 + 0.056;
    let el = asin(clamp(dir.y, -1.0, 1.0));
    let uv = vec2<f32>(fract(az), clamp(0.49 - el / 3.14159265, 0.0, 1.0));
    let c = textureSampleLevel(sky_tex, sky_smp, uv, 0.0).rgb;
    return vec4<f32>(grade(c) + (hash21(i.pos.xy) - 0.5) * (1.5 / 255.0), 1.0);
}
