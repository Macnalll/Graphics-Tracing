#version 330 core

// SSAO step 3, change colours based on occlusion and bloom

in vec2 uv;

// full scene
uniform sampler2D sceneTexture;
// occlusion
uniform sampler2D ssaoTexture;
uniform vec2 texelSize;

// bloom threshold & strength
uniform float threshold;
uniform float intensity;
uniform int useSSAO;
uniform int useBloom;

out vec3 finalColor;

void main()
{
    vec3 base = texture(sceneTexture, uv).rgb;

    // SSAO darken occluded pixels
    if (useSSAO == 1) {
        float ao = 0.0;
        for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        ao += texture(ssaoTexture, uv + (vec2(x, y) - 1.5) * texelSize).r;
        base *= ao / 16.0;
    }

    // Tutorial code for bloom
    if (useBloom == 1) {
        const int r = 6;
        vec3 bloom = vec3(0.0);
        for (int y = -r; y <= r; ++y)
        for (int x = -r; x <= r; ++x) {
            vec3 c = texture(sceneTexture, uv + vec2(x, y) * texelSize * 2.0).rgb;
            float luminance = dot(c, vec3(0.2126, 0.7152, 0.0722));   // Estimate luminance
            if (luminance > threshold) // Only bright pixels contribute to the glow
                bloom += c;
        }
        float n = float(2 * r + 1);
        bloom /= (n * n);
        base += bloom * intensity;
    }

    finalColor = base;
}