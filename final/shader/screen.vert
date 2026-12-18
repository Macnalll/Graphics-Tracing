
#version 330 core

// Fullscreen quad for the post-processing passes (SSAO and bloom)
layout(location = 0) in vec2 vertexPosition;

out vec2 uv;

void main() {
    uv = vertexPosition * 0.5 + 0.5;
    gl_Position = vec4(vertexPosition, 0.0, 1.0);
}