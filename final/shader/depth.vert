#version 330 core

// Depth pass, transform vertices to clip space
layout(location = 0) in vec3 vertexPosition;

uniform mat4 lightMVP;

uniform mat4 M;
uniform int useHeight;

// Lift the depth the same as the seabed tiles are
// same as seabedHeight in tile_basic.cpp and tile.vert
float seabedHeight(vec2 p) {
    float h = 1.6 * sin(0.050 * p.x + 0.3) * cos(0.043 * p.y - 0.7)
    + 0.8 * sin(0.110 * p.x - 0.9) * sin(0.093 * p.y + 1.3)
    + 0.35 * sin(0.23 * p.x + 0.19 * p.y)
    + 1.0;
    return h * smoothstep(7.0, 12.0, abs(p.y));
}

void main() {
    vec3 position = vertexPosition;
    if (useHeight == 1) {
        position.y += seabedHeight((M * vec4(position, 1.0)).xz);
    }
    gl_Position = lightMVP * vec4(position, 1.0);
}