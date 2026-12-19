#version 330 core

in vec3 color;
in vec2 uv;
in vec3 worldPosition;
in vec3 worldNormal;

uniform sampler2D textureSampler;
uniform vec3 cameraPosition;
uniform vec3 waterColor;

// output colour and the normal for SSAO
layout(location = 0) out vec3 finalColor;
layout(location = 1) out vec3 normalOutput;
layout(location = 2) out vec3 albedoOutput;
layout(location = 3) out float maskOutput;
layout(location = 4) out vec3 radianceOutput;

uniform int excludeFromGI;

// Glow added to the lighting for jellyfish bloom
uniform vec3 emission;

uniform vec3 lightDirection;
uniform vec3 lightIntensity;

// shadow mapping (pass 2)
uniform mat4 lightVP;
uniform sampler2D shadowMap;

const float PI = 3.14159265;
const vec3 ambientLight = vec3(0.30, 0.38, 0.42);

vec3 toneMap(vec3 c) {
	return c / (1.0 + c);
}

vec3 gammaCorrect(vec3 c) {
	return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}

// Returns 0.2 if the fragment is in shadow, 1.0 if it is lit
float computeShadow(vec3 worldPos) {
	// Project the fragment into the lights clip space
	vec4 lightClip = lightVP * vec4(worldPos, 1.0);
	vec3 ndc = lightClip.xyz / lightClip.w;

	// move from [-1, 1] to [0, 1]
	vec2 uv = ndc.xy * 0.5 + 0.5;
	float depth = ndc.z * 0.5 + 0.5;

	// treat as fully lit outside light area
	if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth > 1.0) return 1.0;

	float existingDepth = texture(shadowMap, uv).r;
	return (depth >= existingDepth + 1e-3) ? 0.2 : 1.0;
}

void main()
{
	// Surface colour
	vec3 albedo = pow(color * texture(textureSampler, uv).rgb, vec3(2.2));

	// Face the normal side of seaweed/coral to the camera,
	// as both sides are drawn for shadows
	vec3 normal = normalize(worldNormal);
	if (!gl_FrontFacing) normal = -normal;

	// Lambertian shading from the directional light
	vec3 light = -lightDirection;
	float cosTheta = max(dot(normal, light), 0.0);
	vec3 direct = (albedo / PI) * lightIntensity * cosTheta * computeShadow(worldPosition);
	vec3 ambient = albedo * ambientLight;
	vec3 radiance = direct + ambient;

	// Tone mapping and gamma correction
	vec3 surfaceColor = gammaCorrect(toneMap(radiance)) + emission;

	// Fog to hide the edge of the tile grid
	float fog = exp(-pow(length(worldPosition - cameraPosition) / 25.0, 2.0));
	finalColor = mix(waterColor, surfaceColor, fog);
	normalOutput = normal;
	
	albedoOutput = albedo;
	maskOutput = (excludeFromGI == 1) ? 0.0 : 1.0;
	radianceOutput = radiance;
}