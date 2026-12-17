#version 330 core

// Skinned vertex shader for the manta ray

layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexNormal;
layout(location = 2) in vec2 vertexUV;       // the manta has no UVs
layout(location = 3) in vec4 jointIndices;   // JOINTS_0 (4 joint indices per vertex)
layout(location = 4) in vec4 jointWeights;   // WEIGHTS_0 (4 weights per vertex, sum = 1)

// Output data, to be interpolated for each fragment
out vec3 worldPosition;
out vec3 worldNormal;

uniform mat4 MVP;
uniform mat4 M;

// has 17 joints
const int MAX_JOINTS = 20;
uniform mat4 jointMatrices[MAX_JOINTS];

void main() {
	mat4 skinMatrix = jointWeights.x * jointMatrices[int(jointIndices.x)] + jointWeights.y * jointMatrices[int(jointIndices.y)]
		+ jointWeights.z * jointMatrices[int(jointIndices.z)] + jointWeights.w * jointMatrices[int(jointIndices.w)];
	
	vec4 skinnedPosition = skinMatrix * vec4(vertexPosition, 1.0);
	gl_Position = MVP * skinnedPosition;
	
	worldPosition = (M * skinnedPosition).xyz;
	worldNormal = normalize(mat3(M) * mat3(skinMatrix) * vertexNormal);
}
