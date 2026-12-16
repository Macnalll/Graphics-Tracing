#version 330 core

// Input
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexColor;
layout(location = 2) in vec2 vertexUV;

// Output data, to be interpolated for each fragment
out vec3 color;
out vec2 uv;
out vec3 worldPosition;

// Matrix for vertex transformation
uniform mat4 MVP;
uniform mat4 M;

void main() {
	// Transform vertex
	gl_Position = MVP * vec4(vertexPosition, 1);

	// Pass vertex color and UV  & world position to the fragment shader
	color = vertexColor;
	uv = vertexUV;
	worldPosition = (M * vec4(vertexPosition, 1)).xyz;
}
