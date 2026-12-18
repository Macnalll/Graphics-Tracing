#version 330 core

// Input
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexColor;
layout(location = 2) in vec2 vertexUV;
layout(location = 3) in vec3 vertexNormal;

// Output data, to be interpolated for each fragment
out vec3 color;
out vec2 uv;
out vec3 worldPosition;
out vec3 worldNormal;

// Matrix for vertex transformation
uniform mat4 MVP;
uniform mat4 M;

uniform int useHeight;

// same as seabedHeight in final_project.cpp, for finding how high each 
// floor tile is
float seabedHeight(vec2 p) {
	float h = 1.6 * sin(0.050 * p.x + 0.3) * cos(0.043 * p.y - 0.7)
	+ 0.8 * sin(0.110 * p.x - 0.9) * sin(0.093 * p.y + 1.3)
	+ 0.35 * sin(0.23 * p.x + 0.19 * p.y)
	+ 1.0;
	return h * smoothstep(7.0, 12.0, abs(p.y));
}

void main() {
	vec3 position = vertexPosition;
	vec3 normal = normalize(mat3(M) * vertexNormal);

	if (useHeight == 1) {
		// height depends on world space position
		vec2 xz = (M * vec4(position, 1.0)).xz;
		position.y += seabedHeight(xz);
		
		// normal (needed for lighting and shadows)
		float e = 0.25;
		float dx = seabedHeight(xz + vec2(e, 0.0)) - seabedHeight(xz - vec2(e, 0.0));
		float dz = seabedHeight(xz + vec2(0.0, e)) - seabedHeight(xz - vec2(0.0, e));
		normal = normalize(vec3(-dx, 2.0 * e, -dz));
	}

	// Transform vertex
	gl_Position = MVP * vec4(position, 1);

	// Pass vertex color and UV  & world position to the fragment shader
	color = vertexColor;
	uv = vertexUV;
	worldPosition = (M * vec4(position, 1)).xyz;
	worldNormal = normal;
}
