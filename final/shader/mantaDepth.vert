#version 330 core

// Manta depth pass, with same skinning as manta.vert, so the shadow
// has the same movement
layout(location = 0) in vec3 vertexPosition;
layout(location = 3) in vec4 jointIndices;
layout(location = 4) in vec4 jointWeights;

uniform mat4 lightMVP;

const int MAX_JOINTS = 20;
uniform mat4 jointMatrices[MAX_JOINTS];

void main() {
    mat4 skinMatrix = jointWeights.x * jointMatrices[int(jointIndices.x)] + jointWeights.y * jointMatrices[int(jointIndices.y)]
        + jointWeights.z * jointMatrices[int(jointIndices.z)] + jointWeights.w * jointMatrices[int(jointIndices.w)];

    gl_Position = lightMVP * skinMatrix * vec4(vertexPosition, 1.0);
}