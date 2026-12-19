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

// path tracer
// bounced light arriving
uniform sampler2D ptIndirectTexture;
// path-traced glass colour, a = 1 where there is glass
uniform sampler2D ptGlassTexture;
// each surface's light before fog
uniform sampler2D radianceTexture;
uniform sampler2D albedoTexture;
uniform sampler2D maskTexture; 
uniform sampler2D normalTexture;
uniform sampler2D depthTexture;
uniform mat4 invVP;
uniform vec3 cameraPosition;
uniform vec3 waterColor;
uniform int usePT;

vec3 toneMap(vec3 c) {
    return c / (1.0 + c);
}

vec3 gammaCorrect(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}

out vec3 finalColor;

void main()
{
    vec3 base = texture(sceneTexture, uv).rgb;

    // Diffuse interreflection, add the path-traced bounce light to the surface's own light
    if (usePT == 1 && texture(maskTexture, uv).r > 0.5) {
        vec4 p = invVP * vec4(uv * 2.0 - 1.0, texture(depthTexture, uv).r * 2.0 - 1.0, 1.0);
        float dist = length(p.xyz / p.w - cameraPosition);
        vec3 n0 = texture(normalTexture, uv).xyz;

        // Paths were traced at a quarter of the resolution with one path per pixel,
        // using an edge aware 5 x 5 blur to smooth the noise, with only samples from the same
        // surface so light doesn't bleed across edges
        vec2 ptTexel = 4.0 * texelSize;
        vec3 indirect = vec3(0.0);
        float total = 0.0;
        for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x) {
            vec2 t = uv + vec2(x, y) * ptTexel;
            vec4 g = texture(ptIndirectTexture, t);
            if (g.a <= 0.0) continue;
            float w = exp(-abs(g.a - dist) / (0.02 * dist + 0.05));
            w *= pow(max(dot(n0, texture(normalTexture, t).xyz), 0.0), 8.0);
            indirect += g.rgb * w;
            total += w;
        }
        if (total > 0.0) indirect /= total;

        vec3 radiance = texture(radianceTexture, uv).rgb + texture(albedoTexture, uv).rgb * indirect;
        float fog = exp(-pow(dist / 25.0, 2.0));
        base = mix(waterColor, gammaCorrect(toneMap(radiance)), fog);
    }

    // SSAO darken occluded pixels
    if (useSSAO == 1) {
        float ao = 0.0;
        for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        ao += texture(ssaoTexture, uv + (vec2(x, y) - 1.5) * texelSize).r;
        base *= ao / 16.0;
    }
    
    // path traced glass, replacing pixels with the colour of the found paths
    if (usePT == 1) {
        vec4 g = texture(ptGlassTexture, uv);
        base = base * (1.0 - g.a) + g.rgb;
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