#version 330 core

in vec3 color;
in vec2 uv;
in vec3 worldPosition;

uniform sampler2D textureSampler;
uniform vec3 cameraPosition;
uniform vec3 waterColor;

out vec3 finalColor;

void main()
{
	vec3 surfaceColor = color * texture(textureSampler, uv).rgb;

	// Fog to hide the edge of the tile grid
	float fog = exp(-pow(length(worldPosition - cameraPosition) / 25.0, 2.0));
	finalColor = mix(waterColor, surfaceColor, fog);
}