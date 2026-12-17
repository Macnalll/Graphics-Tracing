#version 330 core

// Same underwater fog as tile.frag.
// worldNormal is passed in for lighting, which will be added later

in vec3 worldPosition;
in vec3 worldNormal;

uniform vec3 baseColor;
uniform vec3 cameraPosition;
uniform vec3 waterColor;

out vec3 finalColor;

void main()
{
    float fog = exp(-pow(length(worldPosition - cameraPosition) / 25.0, 2.0));
    finalColor = mix(waterColor, baseColor, fog);
}