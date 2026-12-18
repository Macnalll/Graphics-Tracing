#version 330 core

// for each pixel, read its depth and normal (recorded in step 1), then compare
// with the depth of a 4x4 group of neighbouring pixels. Neighbours that sit
// in front darken the pixel.

in vec2 uv;

uniform sampler2D depthMap;
uniform sampler2D normalMap;
uniform mat4 invVP;
uniform vec3 cameraPosition;
uniform vec2 texelSize;
uniform float focalLength;

out float occlusion;

// how far to look around pixel
const float radius = 0.6;
const float strength = 2.5;
// ignore pixels level with surface
const float bias = 0.1;

// Rebuild a pixels world position from its depth
vec3 worldPosition(vec2 t) {
    float depth = texture(depthMap, t).r;
    vec4 p = invVP * vec4(t * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
}

void main() {
    // Return if nothing occluding
    if (texture(depthMap, uv).r >= 1.0) { occlusion = 1.0; return; }

    vec3 P = worldPosition(uv);
    vec3 N = normalize(texture(normalMap, uv).xyz);
    float dist = length(P - cameraPosition);

    // change spacing based on distance from camera
    float stepPixels = max(radius * focalLength / dist / 1.5, 1.0);
    
    // Change the banding into fine noise, which post.frag removes
    float angle = 6.2832 * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    mat2 rotation = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));

    float occ = 0.0;
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            vec2 offset = rotation * ((vec2(x, y) - 1.5) * stepPixels);
            vec3 S = worldPosition(uv + offset * texelSize);
            vec3 v = S - P;
            float len = length(v);
            // in front of the surface, and close enough to matter
            float facing = max(dot(N, v) / (len + 1e-4) - bias, 0.0);
            float range = 1.0 - smoothstep(radius, 2.0 * radius, len);
            occ += facing * range;
        }
    }
    occlusion = clamp(1.0 - strength * occ / 16.0, 0.0, 1.0);

    // Fade out with the fog, so far away water isn't darkened
    float fog = exp(-pow(dist / 25.0, 2.0));
    occlusion = mix(1.0, occlusion, fog);
}