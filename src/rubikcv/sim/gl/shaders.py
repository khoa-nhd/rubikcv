"""GLSL for the stickerless cube renderer. One program, three modes:
u_mode 0 = shaded colour (Blinn-Phong + fresnel rim), u_mode 1 = labels (fid + 1, seg, 0, 1),
u_mode 2 = body coordinates (x, y, z in cube units of edge 2, 1); alpha 0 on hands."""

VERTEX = """
#version 330
in vec3 in_pos;
in vec3 in_nrm;
in float in_fid;
in float in_cubie;
in float in_kind;

uniform mat3 u_R;          // cube -> OpenCV camera
uniform vec3 u_t;
uniform mat4 u_P;          // OpenCV camera -> clip (built from K)
uniform mat3 u_turn;       // rotation of the turning block, cube coords
uniform float u_moved[26]; // 1 = cubie belongs to the turning block
uniform mat3 u_cbody;      // mode 2: applied to the rest position of static cubies (turn^T for wide turns)

out vec3 v_cam;
out vec3 v_nrm;
out vec3 v_body;
flat out int v_fid;
flat out int v_kind;

void main() {
    vec3 p = in_pos;
    vec3 n = in_nrm;
    int c = int(in_cubie + 0.5);
    if (in_cubie > -0.5 && u_moved[c] > 0.5) {
        p = u_turn * p;
        n = u_turn * n;
    }
    vec3 b = in_pos;
    if (in_cubie > -0.5 && u_moved[c] < 0.5) b = u_cbody * b;
    v_body = b * (2.0 / 3.0);   // mesh edge is 3, body coords use edge 2
    vec3 cam = u_R * p + u_t;
    v_cam = cam;
    v_nrm = u_R * n;
    v_fid = int(floor(in_fid + 0.5));
    v_kind = int(in_kind + 0.5);
    gl_Position = u_P * vec4(cam, 1.0);
}
"""

FRAGMENT = """
#version 330
in vec3 v_cam;
in vec3 v_nrm;
in vec3 v_body;
flat in int v_fid;
flat in int v_kind;

uniform int u_mode;
uniform vec3 u_fcol[54];   // rgb 0..1 of each facelet's colour
uniform float u_fseg[54];  // seg class of each facelet
uniform int u_ring_fid;    // facelet whose cap shows the logo ring, -1 = none
uniform vec3 u_body;
uniform vec3 u_ring;
uniform vec3 u_hand;
uniform vec3 u_light_dir;  // towards the light, camera coords
uniform vec3 u_light_rgb;
uniform float u_ambient;
uniform float u_specular;
uniform float u_shininess;
uniform float u_rim;

out vec4 f_out;

void main() {
    bool ring = v_kind == 2 && v_fid == u_ring_fid;
    if (u_mode == 1) {
        float seg;
        if (v_kind == 3) seg = 0.0;
        else if (v_kind == 0 || ring) seg = 1.0;
        else seg = u_fseg[v_fid];
        f_out = vec4(float(v_fid + 1), seg, 0.0, 1.0);
        return;
    }
    if (u_mode == 2) {
        f_out = v_kind == 3 ? vec4(0.0) : vec4(v_body, 1.0);
        return;
    }
    vec3 base;
    float gloss = 1.0;
    if (v_kind == 3) { base = u_hand; gloss = 0.25; }
    else if (v_kind == 0) { base = u_body; gloss = 0.6; }
    else if (ring) base = u_ring;
    else base = u_fcol[v_fid];

    vec3 N = normalize(v_nrm);
    vec3 V = normalize(-v_cam);
    if (dot(N, V) < 0.0) N = -N;
    vec3 L = normalize(u_light_dir);
    vec3 H = normalize(L + V);
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, H), 0.0), u_shininess) * u_specular * gloss;
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0) * u_rim;
    vec3 col = base * (u_ambient + (1.0 - u_ambient) * diff * u_light_rgb)
             + spec * u_light_rgb + fres * u_light_rgb * mix(vec3(1.0), base, 0.5);
    f_out = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
