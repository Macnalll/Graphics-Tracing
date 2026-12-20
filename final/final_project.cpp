#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtc/quaternion.hpp>

#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <tiny_gltf.h>

#include <render/shader.h>

#include <vector>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <map>
#include <cassert>
#include <cstring>

static GLFWwindow *window;
static const int windowWidth = 1280;
static const int windowHeight = 720;

static void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode);

static glm::vec3 eye_center(0.0f, 4.0f, -14.0f);
static glm::vec3 lookat(0.0f, 0.0f, 0.0f);
static glm::vec3 up(0.0f, 1.0f, 0.0f);
static float FoV = 45.0f;
static float zNear = 0.1f;
static float zFar = 200.0f;

static float cameraYaw = 0.0f;
static float cameraPitch = -0.25f;
static const float moveStep = 0.5f;
static const float turnStep = 0.05f;

static bool freeCamera = false;
static bool resetRequested = false;
static const float mantaMaxSpeed = 5.0f;
static const float mantaTurnSpeed = 1.6f;
static const float mantaClimbSpeed = 2.0f;
static const float followDistance = 8.0f;
static const float followHeight = 3.0f;

static const float TILE_SIZE = 16.0f;
static const int TILE_RADIUS = 3;
static const float ROAD_HALF_WIDTH = 3.2f;
static const glm::vec3 waterColor(0.12f, 0.36f, 0.45f);

// light mapping, coming from a direction (the sun) rather than a single point
static glm::vec3 lightDirection = glm::normalize(glm::vec3(-0.35f, -1.0f, -0.25f));
static glm::vec3 lightIntensity(7.0f, 7.0f, 7.0f);
static glm::vec3 lightUp(0.0f, 0.0f, 1.0f);
static const int shadowMapWidth = 2048;
static const int shadowMapHeight = 2048;
static const float shadowHalfSize = 35.0f;
static const float shadowDepthRange = 60.0f;

// shadow mapping
static GLuint shadowFBO = 0;
static GLuint shadowTexture = 0;

// Screen space post processing (bloom and SSAO)
static int screenWidth, screenHeight;
static GLuint sceneFBO = 0;
static GLuint sceneColorTexture = 0;
static GLuint sceneNormalTexture = 0;
static GLuint sceneDepthTexture = 0;
static GLuint ssaoFBO = 0;
static GLuint ssaoTexture = 0;
// path tracing postprocesing
static GLuint sceneAlbedoTexture = 0;
static GLuint sceneMaskTexture = 0;
static GLuint sceneRadianceTexture = 0;
// bloom only above a threshold
static float bloomThreshold = 0.95f;
static float bloomIntensity = 2.0f;
// b key for bloom
static bool useBloom = true;
// o key for SSAO
static bool useSSAO = true;

// Path tracing textures
static bool pathTracing = false;
static GLuint ptIndirectTexture = 0;
static GLuint ptGlassTexture = 0;
// check time between pathtraced frames
static float ptMilliseconds = 0.0f;

static bool introPlaying = true;

// varied surface level outside of the road
static const float FLAT_HALF_WIDTH = 7.0f;
static const float HILL_BLEND = 5.0f;
static float seabedHeight(float x, float z) {
	float h = 1.6f * std::sin(0.050f * x + 0.3f) * std::cos(0.043f * z - 0.7f)
			+ 0.8f * std::sin(0.110f * x - 0.9f) * std::sin(0.093f * z + 1.3f)
			+ 0.35f * std::sin(0.23f * x + 0.19f * z)
			+ 1.0f;
	float t = glm::clamp((std::fabs(z) - FLAT_HALF_WIDTH) / HILL_BLEND, 0.0f, 1.0f);
	float blend = t * t * (3.0f - 2.0f * t);
	return h * blend;
}

static void updateLookat() {
	glm::vec3 viewDir(std::sin(cameraYaw) * std::cos(cameraPitch),
	                  std::sin(cameraPitch),
	                  std::cos(cameraYaw) * std::cos(cameraPitch));
	lookat = eye_center + viewDir;
}

static GLuint LoadTexture(const char *texture_file_path) {
	int w, h, channels;
	uint8_t *img = stbi_load(texture_file_path, &w, &h, &channels, 4);
	GLuint texture;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);

	// Repeat the image across the surface
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

	if (img) {
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, img);
		glGenerateMipmap(GL_TEXTURE_2D);
	} else {
		std::cout << "Failed to load texture " << texture_file_path << std::endl;
	}
	stbi_image_free(img);
	return texture;
}

static bool createShadowMap() {
	glGenTextures(1, &shadowTexture);
	glBindTexture(GL_TEXTURE_2D, shadowTexture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, shadowMapWidth, shadowMapHeight,
				 0, GL_DEPTH_COMPONENT, GL_FLOAT, NULL);
	
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
	
	GLfloat border[] = { 1.0f, 1.0f, 1.0f, 1.0f };
	glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
	glBindTexture(GL_TEXTURE_2D, 0);
 
	// Frame buffer object with the depth bugger
	glGenFramebuffers(1, &shadowFBO);
	glBindFramebuffer(GL_FRAMEBUFFER, shadowFBO);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadowTexture, 0);
	glDrawBuffer(GL_NONE);
	glReadBuffer(GL_NONE);
 
	bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	return complete;
}

// New screen size texture for rendering
static GLuint createScreenTexture(GLint internalFormat, GLenum format, GLenum type) {
	GLuint texture;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, screenWidth, screenHeight, 0, format, type, NULL);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindTexture(GL_TEXTURE_2D, 0);
	return texture;
}

// SSAO, record the depth and normal map for textures
static bool createSceneFramebuffer() {
	sceneColorTexture = createScreenTexture(GL_RGB16F, GL_RGB, GL_FLOAT);
	sceneNormalTexture = createScreenTexture(GL_RGB16F, GL_RGB, GL_FLOAT);
	sceneAlbedoTexture = createScreenTexture(GL_RGB16F, GL_RGB, GL_FLOAT);
	sceneMaskTexture = createScreenTexture(GL_R8, GL_RED, GL_UNSIGNED_BYTE);
	sceneRadianceTexture = createScreenTexture(GL_RGB16F, GL_RGB, GL_FLOAT);
	sceneDepthTexture = createScreenTexture(GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_FLOAT);

	glGenFramebuffers(1, &sceneFBO);
	glBindFramebuffer(GL_FRAMEBUFFER, sceneFBO);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sceneColorTexture, 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, sceneNormalTexture, 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, sceneAlbedoTexture, 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT3, GL_TEXTURE_2D, sceneMaskTexture, 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT4, GL_TEXTURE_2D, sceneRadianceTexture, 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sceneDepthTexture, 0);
	// finalColor 0, normalOutput 1, albedoOutput 2, maskOutput 3, radianceOutput 4
	GLenum drawBuffers[5] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2,
							  GL_COLOR_ATTACHMENT3, GL_COLOR_ATTACHMENT4 };
	glDrawBuffers(5, drawBuffers);

	bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if (!complete) std::cerr << "Scene framebuffer is incomplete." << std::endl;
	return complete;
}

// SSAO, writes one occlusion value per pixel based on depth value of neighbouring pixels
static bool createSSAOFramebuffer() {
	ssaoTexture = createScreenTexture(GL_R8, GL_RED, GL_UNSIGNED_BYTE);

	glGenFramebuffers(1, &ssaoFBO);
	glBindFramebuffer(GL_FRAMEBUFFER, ssaoFBO);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ssaoTexture, 0);

	bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if (!complete) std::cerr << "SSAO framebuffer is incomplete." << std::endl;
	return complete;
}

// Ground tile
struct SeabedTile {
	glm::vec3 position;
	glm::vec3 scale;

	static const int GRID = 32;

	// Buffers are now filled in with a function
	// rather than manually as they are not all the same size
	std::vector<GLfloat> vertex_buffer_data;
	std::vector<GLfloat> color_buffer_data;
	std::vector<GLfloat> uv_buffer_data;
	std::vector<GLuint> index_buffer_data;

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint colorBufferID;
	GLuint uvBufferID;
	GLuint indexBufferID;
	GLuint textureID;

	// Shader variable IDs
	GLuint mvpMatrixID;
	GLuint modelMatrixID;
	GLuint cameraPositionID;
	GLuint waterColorID;
	GLuint textureSamplerID;
	GLuint useHeightID;
	GLuint programID;

	// Light & shadow map
	GLuint lightDirectionID;
	GLuint lightIntensityID;
	GLuint lightVPID;
	GLuint shadowMapID;
	GLuint depthProgramID;
	GLuint depthMVPID;
	GLuint depthModelMatrixID;
	GLuint depthUseHeightID;
	
	void initialize(glm::vec3 position, glm::vec3 scale) {
		this->position = position;
		this->scale = scale;

		// vertices between -1 and 1
		for (int i = 0; i <= GRID; ++i) {
			for (int j = 0; j <= GRID; ++j) {
				float u = (float)j / GRID, v = (float)i / GRID;
				vertex_buffer_data.insert(vertex_buffer_data.end(), { -1.0f + 2.0f * u, 0.0f, -1.0f + 2.0f * v });
				color_buffer_data.insert(color_buffer_data.end(), { 1.0f, 1.0f, 1.0f });
				uv_buffer_data.insert(uv_buffer_data.end(), { 4.0f * u, 4.0f * v });
			}
		}
		for (int i = 0; i < GRID; ++i) {
			for (int j = 0; j < GRID; ++j) {
				GLuint a = i * (GRID + 1) + j, b = a + GRID + 1;
				index_buffer_data.insert(index_buffer_data.end(), { a, b, a + 1, a + 1, b, b + 1 });
				index_buffer_data.insert(index_buffer_data.end(), { a, a + 1, b, a + 1, b + 1, b });
			}
		}

		// Create array and buffer objects
		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);
		
		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, vertex_buffer_data.size() * sizeof(GLfloat), vertex_buffer_data.data(), GL_STATIC_DRAW);
		
		glGenBuffers(1, &colorBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, color_buffer_data.size() * sizeof(GLfloat), color_buffer_data.data(), GL_STATIC_DRAW);
		
		glGenBuffers(1, &uvBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glBufferData(GL_ARRAY_BUFFER, uv_buffer_data.size() * sizeof(GLfloat), uv_buffer_data.data(), GL_STATIC_DRAW);
		
		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_buffer_data.size() * sizeof(GLuint), index_buffer_data.data(), GL_STATIC_DRAW);
		
		programID = LoadShadersFromFile("../final/shader/tile.vert", "../final/shader/tile.frag");
		if (programID == 0) {
			std::cerr << "Failed to load shaders." << std::endl;
		}
		
		mvpMatrixID = glGetUniformLocation(programID, "MVP");
		modelMatrixID = glGetUniformLocation(programID, "M");
		cameraPositionID = glGetUniformLocation(programID, "cameraPosition");
		waterColorID = glGetUniformLocation(programID, "waterColor");
		textureSamplerID = glGetUniformLocation(programID, "textureSampler");
		useHeightID = glGetUniformLocation(programID, "useHeight");

		lightDirectionID = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		lightVPID = glGetUniformLocation(programID, "lightVP");
		shadowMapID = glGetUniformLocation(programID, "shadowMap");

		// depth shaders
		depthProgramID = LoadShadersFromFile("../final/shader/depth.vert", "../final/shader/depth.frag");
		if (depthProgramID == 0) {
			std::cerr << "Failed to load depth shaders." << std::endl;
		}
		depthMVPID = glGetUniformLocation(depthProgramID, "lightMVP");
		depthModelMatrixID = glGetUniformLocation(depthProgramID, "M");
		depthUseHeightID = glGetUniformLocation(depthProgramID, "useHeight");
		
		textureID = LoadTexture("../final/assets/sand.jpg");
	}

	// draw the tile from the light direction
	void renderDepth(glm::mat4 lightVP) {
		glUseProgram(depthProgramID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::scale(modelMatrix, scale);

		glm::mat4 lightMVP = lightVP * modelMatrix;
		glUniformMatrix4fv(depthMVPID, 1, GL_FALSE, &lightMVP[0][0]);
		glUniformMatrix4fv(depthModelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
		glUniform1i(depthUseHeightID, 1);

		glDrawElements(GL_TRIANGLES, (GLsizei)index_buffer_data.size(), GL_UNSIGNED_INT, (void *)0);

		glDisableVertexAttribArray(0);
	}
	
	void render(glm::mat4 cameraMatrix, glm::mat4 lightVP, GLuint shadowTex) {
		glUseProgram(programID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(2);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, 0);

		// normal for flat tile, replaced in tile.vert
		glVertexAttrib3f(3, 0, 1, 0);
		
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		// Model transform
		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::scale(modelMatrix, scale);

		// Set MVP matrix
		glm::mat4 mvp = cameraMatrix * modelMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
		
		// Fog model matrix and camera position
		glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
		glUniform3fv(cameraPositionID, 1, &eye_center[0]);
		glUniform3fv(waterColorID, 1, &waterColor[0]);

		// Set light data
		glUniform3fv(lightDirectionID, 1, &lightDirection[0]);
		glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);
		glUniformMatrix4fv(lightVPID, 1, GL_FALSE, &lightVP[0][0]);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, shadowTex);
		glUniform1i(shadowMapID, 1);
		
		// Set textureSampler to use texture unit 0
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glUniform1i(textureSamplerID, 0);
		glUniform1i(useHeightID, 1);
		
		glDrawElements(GL_TRIANGLES, (GLsizei)index_buffer_data.size(), GL_UNSIGNED_INT, (void *)0);

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glDisableVertexAttribArray(2);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteBuffers(1, &uvBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		glDeleteTextures(1, &textureID);
		glDeleteProgram(programID);
		glDeleteProgram(depthProgramID);
	}
};

// Road tile, sitting above the seabed plane
struct Road {
	glm::vec3 position;
	glm::vec3 scale;

	GLfloat vertex_buffer_data[12] = {
		-1.0f, 0.0f, -1.0f,
		 1.0f, 0.0f, -1.0f,
		 1.0f, 0.0f,  1.0f,
		-1.0f, 0.0f,  1.0f,
	};

	GLfloat color_buffer_data[12] = {
		1.0f, 1.0f, 1.0f,
		1.0f, 1.0f, 1.0f,
		1.0f, 1.0f, 1.0f,
		1.0f, 1.0f, 1.0f,
	};
	
	GLfloat uv_buffer_data[8] = {
		0.0f, 0.0f,
		1.0f, 0.0f,
		1.0f, 1.0f,
		0.0f, 1.0f,
	};

	GLuint index_buffer_data[6] = {
		0, 2, 1,
		0, 3, 2,
	};

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint colorBufferID;
	GLuint uvBufferID;
	GLuint indexBufferID;
	GLuint textureID;

	// Shader variable IDs
	GLuint mvpMatrixID;
	GLuint modelMatrixID;
	GLuint cameraPositionID;
	GLuint waterColorID;
	GLuint textureSamplerID;
	GLuint programID;

	// Light & shadow map
	GLuint lightDirectionID;
	GLuint lightIntensityID;
	GLuint lightVPID;
	GLuint shadowMapID;
	
	void initialize(glm::vec3 position, glm::vec3 scale) {
		this->position = position;
		this->scale = scale;

		// Function to repeat the road image, stretched to a whole number
		float repeats = std::round((2.0f * scale.x) / 9.6f);
		for (int i = 0; i < 4; ++i) {
			uv_buffer_data[2 * i] *= repeats;
		}

		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(vertex_buffer_data), vertex_buffer_data, GL_STATIC_DRAW);

		glGenBuffers(1, &colorBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(color_buffer_data), color_buffer_data, GL_STATIC_DRAW);

		glGenBuffers(1, &uvBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(uv_buffer_data), uv_buffer_data, GL_STATIC_DRAW);

		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(index_buffer_data), index_buffer_data, GL_STATIC_DRAW);

		programID = LoadShadersFromFile("../final/shader/tile.vert", "../final/shader/tile.frag");
		if (programID == 0) {
			std::cerr << "Failed to load shaders." << std::endl;
		}

		mvpMatrixID = glGetUniformLocation(programID, "MVP");
		modelMatrixID = glGetUniformLocation(programID, "M");
		cameraPositionID = glGetUniformLocation(programID, "cameraPosition");
		waterColorID = glGetUniformLocation(programID, "waterColor");
		textureSamplerID = glGetUniformLocation(programID, "textureSampler");

		lightDirectionID = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		lightVPID = glGetUniformLocation(programID, "lightVP");
		shadowMapID = glGetUniformLocation(programID, "shadowMap");
		
		textureID = LoadTexture("../final/assets/road.jpg");
	}

	// no depth render needed as the road is flat on the seabed
	void render(glm::mat4 cameraMatrix, glm::mat4 lightVP, GLuint shadowTex) {
		glUseProgram(programID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(2);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, 0);

		glVertexAttrib3f(3, 0.0f, 1.0f, 0.0f);
		
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::scale(modelMatrix, scale);

		glm::mat4 mvp = cameraMatrix * modelMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
		
		glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
		glUniform3fv(cameraPositionID, 1, &eye_center[0]);
		glUniform3fv(waterColorID, 1, &waterColor[0]);

		glUniform3fv(lightDirectionID, 1, &lightDirection[0]);
		glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);
		glUniformMatrix4fv(lightVPID, 1, GL_FALSE, &lightVP[0][0]);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, shadowTex);
		glUniform1i(shadowMapID, 1);
		
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glUniform1i(textureSamplerID, 0);

		glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, (void *)0);

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glDisableVertexAttribArray(2);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteBuffers(1, &uvBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		glDeleteTextures(1, &textureID);
		glDeleteProgram(programID);
	}
};

struct BusStop {
	glm::vec3 position;
	float rotationY;
	
	std::vector<GLfloat> vertex_buffer_data;
	std::vector<GLfloat> color_buffer_data;
	std::vector<GLfloat> uv_buffer_data;
	std::vector<GLfloat> normal_buffer_data;
	std::vector<GLuint> index_buffer_data;

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint colorBufferID;
	GLuint uvBufferID;
	GLuint normalBufferID;
	GLuint indexBufferID;
	GLuint textureID;

	// Shader variable IDs
	GLuint mvpMatrixID;
	GLuint modelMatrixID;
	GLuint cameraPositionID;
	GLuint waterColorID;
	GLuint textureSamplerID;
	GLuint programID;
	
	// Light & shadow map
	GLuint lightDirectionID;
	GLuint lightIntensityID;
	GLuint lightVPID;
	GLuint shadowMapID;
	
	GLuint depthProgramID;
	GLuint depthMVPID;

	// Adds one triangle, ordered anticlockwise when seen from the outward side
	void addTriangle(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 outward, glm::vec3 color) {
		if (glm::dot(glm::cross(b - a, c - a), outward) < 0.0f) std::swap(b, c);

		GLuint first = (GLuint)(vertex_buffer_data.size() / 3);
		glm::vec3 corners[3] = { a, b, c };
		glm::vec3 normal = glm::normalize(outward);
		for (int i = 0; i < 3; ++i) {
			vertex_buffer_data.insert(vertex_buffer_data.end(), { corners[i].x, corners[i].y, corners[i].z });
			color_buffer_data.insert(color_buffer_data.end(), { color.r, color.g, color.b });
			uv_buffer_data.insert(uv_buffer_data.end(), { 0.0f, 0.0f });
			normal_buffer_data.insert(normal_buffer_data.end(), { normal.x, normal.y, normal.z });
			index_buffer_data.push_back(first + i);
		}
	}

	// Box with centre c and half-size h
	void addBox(glm::vec3 c, glm::vec3 h, glm::vec3 color) {
		for (int axis = 0; axis < 3; ++axis) {
			for (int side = -1; side <= 1; side += 2) {
				glm::vec3 n(0.0f);
				n[axis] = (float)side;
				int u = (axis + 1) % 3, v = (axis + 2) % 3;
				glm::vec3 p[4];
				for (int k = 0; k < 4; ++k) {
					glm::vec3 q = n;
					q[u] = (k == 1 || k == 2) ? 1.0f : -1.0f;
					q[v] = (k >= 2) ? 1.0f : -1.0f;
					p[k] = c + q * h;
				}
				addTriangle(p[0], p[1], p[2], n, color);
				addTriangle(p[0], p[2], p[3], n, color);
			}
		}
	}

	// Poles
	void addCylinder(glm::vec3 base, float height, float radius, glm::vec3 color) {
		const int segments = 12;
		glm::vec3 top = base + glm::vec3(0.0f, height, 0.0f);
		for (int i = 0; i < segments; ++i) {
			float a0 = 2.0f * 3.14159265f * i / segments, a1 = 2.0f * 3.14159265f * (i + 1) / segments;
			glm::vec3 r0(std::cos(a0) * radius, 0.0f, std::sin(a0) * radius);
			glm::vec3 r1(std::cos(a1) * radius, 0.0f, std::sin(a1) * radius);
			glm::vec3 outward = glm::normalize(r0 + r1);
			addTriangle(base + r0, base + r1, top + r1, outward, color);
			addTriangle(base + r0, top + r1, top + r0, outward, color);
			addTriangle(top, top + r0, top + r1, glm::vec3(0, 1, 0), color);
		}
	}

	void initialize(glm::vec3 position, float rotationY) {
		this->position = position;
		this->rotationY = rotationY;

		// Create parts
		glm::vec3 metal(0.45f, 0.47f, 0.5f), roof(0.15f, 0.35f, 0.45f), glass(0.55f, 0.75f, 0.8f);
		glm::vec3 wood(0.45f, 0.3f, 0.18f), signRed(0.85f, 0.1f, 0.1f), white(1.0f, 1.0f, 1.0f);

		// shelter posts
		addCylinder(glm::vec3(-1.1f, 0.0f, -0.5f), 2.4f, 0.05f, metal); 
		addCylinder(glm::vec3(1.1f, 0.0f, -0.5f), 2.4f, 0.05f, metal);
		addBox(glm::vec3(0.0f, 2.45f, -0.2f), glm::vec3(1.3f, 0.05f, 0.6f), roof);
		// back glass, for path tracing
		addBox(glm::vec3(0.0f, 1.35f, -0.55f), glm::vec3(1.1f, 0.95f, 0.02f), glass);
		// bench
		addBox(glm::vec3(0.0f, 0.45f, -0.25f), glm::vec3(0.9f, 0.05f, 0.2f), wood);
		addBox(glm::vec3(0.0f, 0.2f, -0.25f), glm::vec3(0.05f, 0.2f, 0.15f), metal);
		// sign
		addCylinder(glm::vec3(1.8f, 0.0f, 0.4f), 3.2f, 0.06f, metal);
		addBox(glm::vec3(1.8f, 3.35f, 0.4f), glm::vec3(0.08f, 0.42f, 0.42f), signRed);
		addBox(glm::vec3(1.885f, 3.35f, 0.4f), glm::vec3(0.005f, 0.1f, 0.27f), white);
		addBox(glm::vec3(1.715f, 3.35f, 0.4f), glm::vec3(0.005f, 0.1f, 0.27f), white);
		createBuffers();
	}

	// Buffers, shaders and texture for the Bus Stop and Bus
	void createBuffers() {
		// Create array and buffer objects
		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, vertex_buffer_data.size() * sizeof(GLfloat), vertex_buffer_data.data(), GL_STATIC_DRAW);

		glGenBuffers(1, &colorBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, color_buffer_data.size() * sizeof(GLfloat), color_buffer_data.data(), GL_STATIC_DRAW);

		glGenBuffers(1, &uvBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glBufferData(GL_ARRAY_BUFFER, uv_buffer_data.size() * sizeof(GLfloat), uv_buffer_data.data(), GL_STATIC_DRAW);

		glGenBuffers(1, &normalBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, normalBufferID);
		glBufferData(GL_ARRAY_BUFFER, normal_buffer_data.size() * sizeof(GLfloat), normal_buffer_data.data(), GL_STATIC_DRAW);
		
		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_buffer_data.size() * sizeof(GLuint), index_buffer_data.data(), GL_STATIC_DRAW);

		programID = LoadShadersFromFile("../final/shader/tile.vert", "../final/shader/tile.frag");
		if (programID == 0) {
			std::cerr << "Failed to load shaders." << std::endl;
		}

		mvpMatrixID = glGetUniformLocation(programID, "MVP");
		modelMatrixID = glGetUniformLocation(programID, "M");
		cameraPositionID = glGetUniformLocation(programID, "cameraPosition");
		waterColorID = glGetUniformLocation(programID, "waterColor");
		textureSamplerID = glGetUniformLocation(programID, "textureSampler");
		
		lightDirectionID = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		lightVPID = glGetUniformLocation(programID, "lightVP");
		shadowMapID = glGetUniformLocation(programID, "shadowMap");

		// depth shaders
		depthProgramID = LoadShadersFromFile("../final/shader/depth.vert", "../final/shader/depth.frag");
		if (depthProgramID == 0) {
			std::cerr << "Failed to load depth shaders." << std::endl;
		}
		depthMVPID = glGetUniformLocation(depthProgramID, "lightMVP");
		
		GLubyte whitePixel[4] = { 255, 255, 255, 255 };
		glGenTextures(1, &textureID);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, whitePixel);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	}
	
	// draw the bus stop from the light direction
	void renderDepth(glm::mat4 lightVP) {
		glUseProgram(depthProgramID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::rotate(modelMatrix, rotationY, glm::vec3(0.0f, 1.0f, 0.0f));

		glm::mat4 lightMVP = lightVP * modelMatrix;
		glUniformMatrix4fv(depthMVPID, 1, GL_FALSE, &lightMVP[0][0]);

		glDrawElements(GL_TRIANGLES, (GLsizei)index_buffer_data.size(), GL_UNSIGNED_INT, (void *)0);

		glDisableVertexAttribArray(0);
	}

	void render(glm::mat4 cameraMatrix, glm::mat4 lightVP, GLuint shadowTex) {
		glUseProgram(programID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(2);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(3);
		glBindBuffer(GL_ARRAY_BUFFER, normalBufferID);
		glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, 0, 0);
		
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::rotate(modelMatrix, rotationY, glm::vec3(0.0f, 1.0f, 0.0f));

		glm::mat4 mvp = cameraMatrix * modelMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);

		glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
		glUniform3fv(cameraPositionID, 1, &eye_center[0]);
		glUniform3fv(waterColorID, 1, &waterColor[0]);

		// shadow map
		glUniform3fv(lightDirectionID, 1, &lightDirection[0]);
		glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);
		glUniformMatrix4fv(lightVPID, 1, GL_FALSE, &lightVP[0][0]);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, shadowTex);
		glUniform1i(shadowMapID, 1);
		
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glUniform1i(textureSamplerID, 0);

		glDrawElements(GL_TRIANGLES, (GLsizei)index_buffer_data.size(), GL_UNSIGNED_INT, (void *)0);

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glDisableVertexAttribArray(2);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteBuffers(1, &uvBufferID);
		glDeleteBuffers(1, &normalBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		glDeleteTextures(1, &textureID);
		glDeleteProgram(programID);
		glDeleteProgram(depthProgramID);
	}
};

struct Bus : BusStop {
	// Wheel: a cylinder lying across the bus (along z), centre c
	void addWheel(glm::vec3 c, float radius, float halfWidth, glm::vec3 color) {
		const int segments = 12;
		glm::vec3 side(0.0f, 0.0f, halfWidth);
		for (int i = 0; i < segments; ++i) {
			float a0 = 2.0f * 3.14159265f * i / segments, a1 = 2.0f * 3.14159265f * (i + 1) / segments;
			glm::vec3 r0(std::cos(a0) * radius, std::sin(a0) * radius, 0.0f);
			glm::vec3 r1(std::cos(a1) * radius, std::sin(a1) * radius, 0.0f);
			glm::vec3 outward = glm::normalize(r0 + r1);
			// tyre
			addTriangle(c + r0 - side, c + r1 - side, c + r1 + side, outward, color);
			addTriangle(c + r0 - side, c + r1 + side, c + r0 + side, outward, color);
			// both flat sides
			addTriangle(c + side, c + r0 + side, c + r1 + side, glm::vec3(0, 0, 1), color);
			addTriangle(c - side, c + r0 - side, c + r1 - side, glm::vec3(0, 0, -1), color);
		}
	}

	// The bus faces -x (its front is at -x), 10 m long and 2.4 m wide
	void initialize(glm::vec3 position, float rotationY) {
		this->position = position;
		this->rotationY = rotationY;

		glm::vec3 paint(0.8f, 0.15f, 0.12f), roofWhite(0.9f, 0.9f, 0.88f), window(0.1f, 0.14f, 0.18f);
		glm::vec3 tyre(0.08f, 0.08f, 0.08f), headlight(1.0f, 0.95f, 0.7f), taillight(0.9f, 0.05f, 0.05f);
		glm::vec3 bumper(0.2f, 0.2f, 0.22f);

		// body and roof
		addBox(glm::vec3(0.0f, 1.75f, 0.0f), glm::vec3(5.0f, 1.25f, 1.2f), paint);
		addBox(glm::vec3(0.0f, 3.05f, 0.0f), glm::vec3(4.8f, 0.05f, 1.1f), roofWhite);
		// window bands along both sides, windscreen at the front, rear window
		addBox(glm::vec3(0.4f, 2.25f, 1.205f), glm::vec3(4.2f, 0.45f, 0.01f), window);
		addBox(glm::vec3(0.4f, 2.25f, -1.205f), glm::vec3(4.2f, 0.45f, 0.01f), window);
		addBox(glm::vec3(-5.005f, 2.05f, 0.0f), glm::vec3(0.01f, 0.7f, 1.0f), window);
		addBox(glm::vec3(5.005f, 2.35f, 0.0f), glm::vec3(0.01f, 0.35f, 0.9f), window);
		// doors on the bus stop side (+z)
		addBox(glm::vec3(-3.9f, 1.55f, 1.21f), glm::vec3(0.5f, 1.05f, 0.01f), window);
		addBox(glm::vec3(0.8f, 1.55f, 1.21f), glm::vec3(0.5f, 1.05f, 0.01f), window);
		// destination sign above the windscreen
		addBox(glm::vec3(-5.01f, 2.85f, 0.0f), glm::vec3(0.01f, 0.12f, 0.8f), glm::vec3(0.95f, 0.75f, 0.2f));
		// lights and bumpers
		addBox(glm::vec3(-5.02f, 0.9f, 0.85f), glm::vec3(0.02f, 0.12f, 0.2f), headlight);
		addBox(glm::vec3(-5.02f, 0.9f, -0.85f), glm::vec3(0.02f, 0.12f, 0.2f), headlight);
		addBox(glm::vec3(5.02f, 0.95f, 0.9f), glm::vec3(0.02f, 0.2f, 0.15f), taillight);
		addBox(glm::vec3(5.02f, 0.95f, -0.9f), glm::vec3(0.02f, 0.2f, 0.15f), taillight);
		addBox(glm::vec3(-5.05f, 0.6f, 0.0f), glm::vec3(0.05f, 0.1f, 1.15f), bumper);
		addBox(glm::vec3(5.05f, 0.6f, 0.0f), glm::vec3(0.05f, 0.1f, 1.15f), bumper);
		// wheels
		for (float x : { -3.3f, 3.3f })
			for (float z : { -1.03f, 1.03f })
				addWheel(glm::vec3(x, 0.5f, z), 0.5f, 0.15f, tyre);

		createBuffers();
	}
};

#define BUFFER_OFFSET(i) ((char *)NULL + (i))

// hash function for repeatable randomness of objects
static float hash01(int a, int b, int c) {
	unsigned int h = (unsigned int)a * 73856093u ^ (unsigned int)b * 19349663u ^ (unsigned int)c * 83492791u;
	h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
	return (h & 0xffffff) / 16777216.0f;
}

// Load all props into the scene
struct Model {
	glm::mat4 modelMatrix;

	// Decorations, scaled to scene size
	int objectNode;
	glm::mat4 baseMatrix;
	float size;

	// Shader variable IDs
	GLuint mvpMatrixID;
	GLuint modelMatrixID;
	GLuint cameraPositionID;
	GLuint waterColorID;
	GLuint textureSamplerID;
	GLuint programID;
	
	GLuint lightDirectionID;
	GLuint lightIntensityID;
	GLuint lightVPID;
	GLuint shadowMapID;

	GLuint depthProgramID;
	GLuint depthMVPID;
	GLuint textureID;

	// emission specifically for jellyfish bloom
	glm::vec3 emission = glm::vec3(0.0f);
	GLuint emissionID;
	
	// Path tracing mask, ior 1 = left out of the trace mask (bubbles),
	// ior 0 = solid, refractive with refractive index
	int excludeFromGI = 0;
	GLuint excludeFromGIID;
	float ior = 0.0f;
	
	// collision
	bool solid = false;
	float collisionRadius;
	float collisionHeight;
	
	tinygltf::Model model;

	// Each VAO corresponds to each mesh primitive in the GLTF model
	struct PrimitiveObject {
		GLuint vao;
		std::map<int, GLuint> vbos;
	};
	std::vector<PrimitiveObject> primitiveObjects;

	// Multiple meshes in objects, so save the first meshes
	std::map<int, int> meshFirstPrimitive;

	bool loadModel(tinygltf::Model &model, const char *filename) {
		tinygltf::TinyGLTF loader;
		std::string err;
		std::string warn;

		bool res = loader.LoadASCIIFromFile(&model, &err, &warn, filename);
		if (!warn.empty()) {
			std::cout << "WARN: " << warn << std::endl;
		}

		if (!err.empty()) {
			std::cout << "ERR: " << err << std::endl;
		}

		if (!res)
			std::cout << "Failed to load glTF: " << filename << std::endl;
		else
			std::cout << "Loaded glTF: " << filename << std::endl;

		return res;
	}

	// Transform for each node
	glm::mat4 getNodeTransform(const tinygltf::Node &node) {
		glm::mat4 transform(1.0f);
		if (node.matrix.size() == 16) {
			for (int i = 0; i < 16; ++i) transform[i / 4][i % 4] = (float)node.matrix[i];
		} else {
			if (node.translation.size() == 3)
				transform = glm::translate(transform, glm::vec3(node.translation[0], node.translation[1], node.translation[2]));
			if (node.rotation.size() == 4)
				transform *= glm::mat4_cast(glm::quat((float)node.rotation[3], (float)node.rotation[0], (float)node.rotation[1], (float)node.rotation[2]));
			if (node.scale.size() == 3)
				transform = glm::scale(transform, glm::vec3(node.scale[0], node.scale[1], node.scale[2]));
		}
		return transform;
	}

	// Create a bounding box for each mesh that belongs to the node
	void growBounds(int nodeIndex, const glm::mat4 &transform, glm::vec3 &lo, glm::vec3 &hi) {
		const tinygltf::Node &node = model.nodes[nodeIndex];
		if (node.mesh >= 0) {
			for (const tinygltf::Primitive &primitive : model.meshes[node.mesh].primitives) {
				const tinygltf::Accessor &a = model.accessors[primitive.attributes.at("POSITION")];
				for (int c = 0; c < 8; ++c) {
					glm::vec3 corner((c & 1) ? a.maxValues[0] : a.minValues[0],
					                 (c & 2) ? a.maxValues[1] : a.minValues[1],
					                 (c & 4) ? a.maxValues[2] : a.minValues[2]);
					glm::vec3 p = glm::vec3(transform * glm::vec4(corner, 1.0f));
					lo = glm::min(lo, p);
					hi = glm::max(hi, p);
				}
			}
		}
		for (int child : node.children) growBounds(child, transform * getNodeTransform(model.nodes[child]), lo, hi);
	}

	void initialize(const char *filename, const char *nodeName, float scale) {
		if (!loadModel(model, filename)) {
			return;
		}

		// find the object node by its name
		objectNode = -1;
		for (size_t n = 0; n < model.nodes.size(); ++n) {
			if (model.nodes[n].name == nodeName) objectNode = (int)n;
		}
		if (objectNode < 0) {
			std::cerr << "Node not found: " << nodeName << std::endl;
			return;
		}

		// Prepare buffers for rendering
		primitiveObjects = bindModel(model);

		// keep upright rotation, change position and scale based on the world
		glm::mat4 nodeRotation = getNodeTransform(model.nodes[objectNode]);
		nodeRotation[3] = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
		glm::vec3 lo(1e30f), hi(-1e30f);
		growBounds(objectNode, nodeRotation, lo, hi);
		glm::vec3 extent = hi - lo;
		baseMatrix = glm::scale(glm::mat4(1.0f), glm::vec3(scale))
		           * glm::translate(glm::mat4(1.0f), glm::vec3(-0.5f * (lo.x + hi.x), -lo.y, -0.5f * (lo.z + hi.z)))
		           * nodeRotation;
		size = scale * std::max(extent.x, std::max(extent.y, extent.z));
		collisionRadius = 0.85f * 0.5f * scale * std::max(extent.x, extent.z);
		collisionHeight = scale * extent.y;
		modelMatrix = glm::mat4(1.0f);

		// use tile shaders for fog
		programID = LoadShadersFromFile("../final/shader/tile.vert", "../final/shader/tile.frag");
		if (programID == 0) {
			std::cerr << "Failed to load shaders." << std::endl;
		}
		mvpMatrixID = glGetUniformLocation(programID, "MVP");
		modelMatrixID = glGetUniformLocation(programID, "M");
		cameraPositionID = glGetUniformLocation(programID, "cameraPosition");
		waterColorID = glGetUniformLocation(programID, "waterColor");
		textureSamplerID = glGetUniformLocation(programID, "textureSampler");
		
		lightDirectionID = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		lightVPID = glGetUniformLocation(programID, "lightVP");
		shadowMapID = glGetUniformLocation(programID, "shadowMap");
		emissionID = glGetUniformLocation(programID, "emission");
		excludeFromGIID = glGetUniformLocation(programID, "excludeFromGI");
		
		// Depth-only shaders used when rendering from the light
		depthProgramID = LoadShadersFromFile("../final/shader/depth.vert", "../final/shader/depth.frag");
		if (depthProgramID == 0) {
			std::cerr << "Failed to load depth shaders." << std::endl;
		}
		depthMVPID = glGetUniformLocation(depthProgramID, "lightMVP");

		// use a fully white texture to maintain the original colour
		GLubyte whitePixel[4] = { 255, 255, 255, 255 };
		glGenTextures(1, &textureID);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, whitePixel);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	}

	void bindMesh(std::vector<PrimitiveObject> &primitiveObjects,
				tinygltf::Model &model, tinygltf::Mesh &mesh) {

		std::map<int, GLuint> vbos;
		for (size_t i = 0; i < model.bufferViews.size(); ++i) {
			const tinygltf::BufferView &bufferView = model.bufferViews[i];

			int target = bufferView.target;

			if (bufferView.target == 0) {
				continue;
			}

			const tinygltf::Buffer &buffer = model.buffers[bufferView.buffer];
			GLuint vbo;
			glGenBuffers(1, &vbo);
			glBindBuffer(target, vbo);
			glBufferData(target, bufferView.byteLength,
						&buffer.data.at(0) + bufferView.byteOffset, GL_STATIC_DRAW);

			vbos[i] = vbo;
		}

		// record where this mesh's primitives start
		meshFirstPrimitive[(int)(&mesh - &model.meshes[0])] = (int)primitiveObjects.size();

		// Each mesh can contain several primitives (or parts), each we need to
		// bind to an OpenGL vertex array object
		for (size_t i = 0; i < mesh.primitives.size(); ++i) {

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor = model.accessors[primitive.indices];

			GLuint vao;
			glGenVertexArrays(1, &vao);
			glBindVertexArray(vao);

			for (auto &attrib : primitive.attributes) {
				tinygltf::Accessor accessor = model.accessors[attrib.second];
				int byteStride =
					accessor.ByteStride(model.bufferViews[accessor.bufferView]);
				glBindBuffer(GL_ARRAY_BUFFER, vbos[accessor.bufferView]);

				int size = 1;
				if (accessor.type != TINYGLTF_TYPE_SCALAR) {
					size = accessor.type;
				}

				// locations match tile vert, use material's base colour
				int vaa = -1;
				if (attrib.first.compare("POSITION") == 0) vaa = 0;
				if (attrib.first.compare("TEXCOORD_0") == 0) vaa = 2;
				if (attrib.first.compare("NORMAL") == 0) vaa = 3;
				if (vaa > -1) {
					glEnableVertexAttribArray(vaa);
					glVertexAttribPointer(vaa, size, accessor.componentType,
										accessor.normalized ? GL_TRUE : GL_FALSE,
										byteStride, BUFFER_OFFSET(accessor.byteOffset));
				} else {
					std::cout << "vaa missing: " << attrib.first << std::endl;
				}
			}

			// Record VAO for later use
			PrimitiveObject primitiveObject;
			primitiveObject.vao = vao;
			primitiveObject.vbos = vbos;
			primitiveObjects.push_back(primitiveObject);

			glBindVertexArray(0);
		}
	}

	void bindModelNodes(std::vector<PrimitiveObject> &primitiveObjects,
						tinygltf::Model &model,
						tinygltf::Node &node) {
		// Bind buffers for the current mesh at the node
		if ((node.mesh >= 0) && (node.mesh < (int)model.meshes.size())) {
			bindMesh(primitiveObjects, model, model.meshes[node.mesh]);
		}

		// Recursive into children nodes
		for (size_t i = 0; i < node.children.size(); i++) {
			assert((node.children[i] >= 0) && (node.children[i] < (int)model.nodes.size()));
			bindModelNodes(primitiveObjects, model, model.nodes[node.children[i]]);
		}
	}

	std::vector<PrimitiveObject> bindModel(tinygltf::Model &model) {
		std::vector<PrimitiveObject> primitiveObjects;

		// bind for each object individually
		bindModelNodes(primitiveObjects, model, model.nodes[objectNode]);
		return primitiveObjects;
	}

	void drawMesh(const std::vector<PrimitiveObject> &primitiveObjects,
				tinygltf::Model &model, tinygltf::Mesh &mesh) {
		
		int first = meshFirstPrimitive.at((int)(&mesh - &model.meshes[0]));

		for (size_t i = 0; i < mesh.primitives.size(); ++i)
		{
			GLuint vao = primitiveObjects[first + i].vao;
			std::map<int, GLuint> vbos = primitiveObjects[first + i].vbos;

			glBindVertexArray(vao);

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor = model.accessors[primitive.indices];

			// send object's colour as vertexColor
			glm::vec3 baseColor(1.0f);
			if (primitive.material >= 0) {
				const std::vector<double> &f = model.materials[primitive.material].pbrMetallicRoughness.baseColorFactor;
				baseColor = glm::pow(glm::vec3((float)f[0], (float)f[1], (float)f[2]), glm::vec3(1.0f / 2.2f));
			}
			glVertexAttrib3f(1, baseColor.r, baseColor.g, baseColor.b);

			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, vbos.at(indexAccessor.bufferView));

			glDrawElements(primitive.mode, (GLsizei)indexAccessor.count,
						indexAccessor.componentType,
						BUFFER_OFFSET(indexAccessor.byteOffset));

			glBindVertexArray(0);
		}
	}

	void drawModelNodes(const std::vector<PrimitiveObject>& primitiveObjects,
						tinygltf::Model &model, tinygltf::Node &node) {
		// Draw the mesh at the node, and recursively do so for children nodes
		if ((node.mesh >= 0) && (node.mesh < (int)model.meshes.size())) {
			drawMesh(primitiveObjects, model, model.meshes[node.mesh]);
		}
		for (size_t i = 0; i < node.children.size(); i++) {
			drawModelNodes(primitiveObjects, model, model.nodes[node.children[i]]);
		}
	}

	void drawModel(const std::vector<PrimitiveObject>& primitiveObjects,
				tinygltf::Model &model) {
		drawModelNodes(primitiveObjects, model, model.nodes[objectNode]);
	}

	// draw models from light direction
	void renderDepth(glm::mat4 lightVP) {
		glUseProgram(depthProgramID);

		glm::mat4 lightMVP = lightVP * modelMatrix * baseMatrix;
		glUniformMatrix4fv(depthMVPID, 1, GL_FALSE, &lightMVP[0][0]);

		drawModel(primitiveObjects, model);
	}
	
	void render(glm::mat4 cameraMatrix, glm::mat4 lightVP, GLuint shadowTex) {
		glUseProgram(programID);

		// Location, then specific object's size
		glm::mat4 M = modelMatrix * baseMatrix;
		glm::mat4 mvp = cameraMatrix * M;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
		glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &M[0][0]);
		glUniform3fv(cameraPositionID, 1, &eye_center[0]);
		glUniform3fv(waterColorID, 1, &waterColor[0]);

		// shadow map
		glUniform3fv(lightDirectionID, 1, &lightDirection[0]);
		glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);
		glUniformMatrix4fv(lightVPID, 1, GL_FALSE, &lightVP[0][0]);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, shadowTex);
		glUniform1i(shadowMapID, 1);
		
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glUniform1i(textureSamplerID, 0);
		glUniform3fv(emissionID, 1, &emission[0]);
		glUniform1i(excludeFromGIID, excludeFromGI);

		// Draw the GLTF model
		glDisable(GL_CULL_FACE);
		drawModel(primitiveObjects, model);
		glEnable(GL_CULL_FACE);
	}

	void cleanup() {
		for (const PrimitiveObject &primitiveObject : primitiveObjects) {
			glDeleteVertexArrays(1, &primitiveObject.vao);
		}
		// Remove each copy of buffers
		std::vector<GLuint> deleted;
		for (const PrimitiveObject &primitiveObject : primitiveObjects) {
			for (const auto &vbo : primitiveObject.vbos) {
				if (std::find(deleted.begin(), deleted.end(), vbo.second) == deleted.end()) {
					glDeleteBuffers(1, &vbo.second);
					deleted.push_back(vbo.second);
				}
			}
		}
		glDeleteTextures(1, &textureID);
		glDeleteProgram(programID);
		glDeleteProgram(depthProgramID);
	}
};

// List every decoration drawn for the path tracer
struct PlacedModel {
	Model *model;
	glm::mat4 matrix;
};
static std::vector<PlacedModel> placedModels;
static bool recordPlacedModels = false;

// all objects colliding
struct Collider {
	float x, z;
	float radius;
	float bottom, top;
};
static std::vector<Collider> colliders;
static bool recordColliders = false;

// Draw models
static void placeModel(Model &m, glm::mat4 vp, glm::mat4 lightVP, bool depthPass, 
	float x, float y, float z, float yaw, float scale) {
	m.modelMatrix = glm::translate(glm::mat4(1.0f), glm::vec3(x, y, z))
				  * glm::rotate(glm::mat4(1.0f), yaw, glm::vec3(0.0f, 1.0f, 0.0f))
				  * glm::scale(glm::mat4(1.0f), glm::vec3(scale));
	if (depthPass) m.renderDepth(lightVP);
	else m.render(vp, lightVP, shadowTexture);
	if (recordPlacedModels) placedModels.push_back({ &m, m.modelMatrix });
	if (recordColliders && m.solid)
		colliders.push_back({ x, z, m.collisionRadius * scale, y, y + m.collisionHeight * scale });
}

// Place model on seabed
static void placeOnSeabed(Model &m, glm::mat4 vp, glm::mat4 lightVP, bool depthPass,
	float x, float z, float yaw, float scale, float sink) {
	placeModel(m, vp, lightVP, depthPass, x, seabedHeight(x, z) - sink * m.size * scale, z, yaw, scale);
}

// Manta ray - skinned and animated GLTF model that hovers above the sea floor
struct MantaRay {
	//position from centre
	glm::vec3 position;
	float rotationY;
	float scale;
	// turn angle
	float bank = 0.0f;

	// Shader variable IDs
	GLuint mvpMatrixID;
	GLuint jointMatricesID;
	GLuint programID;
	GLuint modelMatrixID;
	GLuint baseColorID;
	GLuint cameraPositionID;
	GLuint waterColorID;

	// Light & shadow map
	GLuint lightDirectionID;
	GLuint lightIntensityID;
	GLuint lightVPID;
	GLuint shadowMapID;
	
	GLuint depthProgramID;
	GLuint depthMVPID;
	GLuint depthJointMatricesID;
	// skip drawing depth shaders in drawMesh, as they have no colour
	bool drawingDepth = false;
	
	tinygltf::Model model;

	// Each VAO corresponds to each mesh primitive in the GLTF model
	struct PrimitiveObject {
		GLuint vao;
		std::map<int, GLuint> vbos;
	};
	std::vector<PrimitiveObject> primitiveObjects;

	// Skinning
	struct SkinObject {
		// Transforms the geometry into the space of the respective joint
		std::vector<glm::mat4> inverseBindMatrices;

		// Transforms the geometry following the movement of the joints
		std::vector<glm::mat4> globalJointTransforms;

		// Combined transforms
		std::vector<glm::mat4> jointMatrices;
	};
	std::vector<SkinObject> skinObjects;

	// Animation
	struct SamplerObject {
		std::vector<float> input;
		std::vector<glm::vec4> output;
		int interpolation;
	};
	struct AnimationObject {
		std::vector<SamplerObject> samplers;	// Animation data
	};
	std::vector<AnimationObject> animationObjects;

	glm::mat4 getNodeTransform(const tinygltf::Node& node) {
		glm::mat4 transform(1.0f);

		if (node.matrix.size() == 16) {
			for (int i = 0; i < 16; ++i) transform[i / 4][i % 4] = (float)node.matrix[i];
		} else {
			if (node.translation.size() == 3) {
				transform = glm::translate(transform, glm::vec3(node.translation[0], node.translation[1], node.translation[2]));
			}
			if (node.rotation.size() == 4) {
				glm::quat q((float)node.rotation[3], (float)node.rotation[0], (float)node.rotation[1], (float)node.rotation[2]);
				transform *= glm::mat4_cast(q);
			}
			if (node.scale.size() == 3) {
				transform = glm::scale(transform, glm::vec3(node.scale[0], node.scale[1], node.scale[2]));
			}
		}
		return transform;
	}

	void computeLocalNodeTransform(const tinygltf::Model& model,
		int nodeIndex,
		std::vector<glm::mat4> &localTransforms)
	{
		const tinygltf::Node &node = model.nodes[nodeIndex];
		localTransforms[nodeIndex] = getNodeTransform(node);
		for (int childIndex : node.children) {
			computeLocalNodeTransform(model, childIndex, localTransforms);
		}
	}

	void computeGlobalNodeTransform(const tinygltf::Model& model,
		const std::vector<glm::mat4> &localTransforms,
		int nodeIndex, const glm::mat4& parentTransform,
		std::vector<glm::mat4> &globalTransforms)
	{
		globalTransforms[nodeIndex] = parentTransform * localTransforms[nodeIndex];
		const tinygltf::Node &node = model.nodes[nodeIndex];
		for (int childIndex : node.children) {
			computeGlobalNodeTransform(model, localTransforms, childIndex,
				globalTransforms[nodeIndex], globalTransforms);
		}
	}

	std::vector<SkinObject> prepareSkinning(const tinygltf::Model &model) {
		std::vector<SkinObject> skinObjects;

		// In our Blender exporter, the default number of joints that may influence a vertex is set to 4, just for convenient implementation in shaders.

		for (size_t i = 0; i < model.skins.size(); i++) {
			SkinObject skinObject;

			const tinygltf::Skin &skin = model.skins[i];

			// Read inverseBindMatrices
			const tinygltf::Accessor &accessor = model.accessors[skin.inverseBindMatrices];
			assert(accessor.type == TINYGLTF_TYPE_MAT4);
			const tinygltf::BufferView &bufferView = model.bufferViews[accessor.bufferView];
			const tinygltf::Buffer &buffer = model.buffers[bufferView.buffer];
			const float *ptr = reinterpret_cast<const float *>(
				buffer.data.data() + accessor.byteOffset + bufferView.byteOffset);

			skinObject.inverseBindMatrices.resize(accessor.count);
			for (size_t j = 0; j < accessor.count; j++) {
				float m[16];
				memcpy(m, ptr + j * 16, 16 * sizeof(float));
				skinObject.inverseBindMatrices[j] = glm::make_mat4(m);
			}

			assert(skin.joints.size() == accessor.count);

			skinObject.globalJointTransforms.resize(skin.joints.size());
			skinObject.jointMatrices.resize(skin.joints.size());

			// Compute joint matrices for the rest pose
			// start from the root nodes rather than skin.joints[0]
			std::vector<glm::mat4> localNodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			std::vector<glm::mat4> globalNodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			for (int rootNodeIndex : model.scenes[model.defaultScene].nodes) {
				computeLocalNodeTransform(model, rootNodeIndex, localNodeTransforms);
				computeGlobalNodeTransform(model, localNodeTransforms, rootNodeIndex,
					glm::mat4(1.0f), globalNodeTransforms);
			}

			for (size_t j = 0; j < skin.joints.size(); ++j) {
				int jointNodeIndex = skin.joints[j];
				skinObject.globalJointTransforms[j] = globalNodeTransforms[jointNodeIndex];
				skinObject.jointMatrices[j] =
					skinObject.globalJointTransforms[j] * skinObject.inverseBindMatrices[j];
			}

			skinObjects.push_back(skinObject);
		}
		return skinObjects;
	}

	int findKeyframeIndex(const std::vector<float>& times, float animationTime)
	{
		int left = 0;
		int right = (int)times.size() - 1;

		while (left <= right) {
			int mid = (left + right) / 2;

			if (mid + 1 < (int)times.size() && times[mid] <= animationTime && animationTime < times[mid + 1]) {
				return mid;
			}
			else if (times[mid] > animationTime) {
				right = mid - 1;
			}
			else { // animationTime >= times[mid + 1]
				left = mid + 1;
			}
		}

		// Target not found
		return (int)times.size() - 2;
	}

	std::vector<AnimationObject> prepareAnimation(const tinygltf::Model &model)
	{
		std::vector<AnimationObject> animationObjects;
		for (const auto &anim : model.animations) {
			AnimationObject animationObject;

			for (const auto &sampler : anim.samplers) {
				SamplerObject samplerObject;

				const tinygltf::Accessor &inputAccessor = model.accessors[sampler.input];
				const tinygltf::BufferView &inputBufferView = model.bufferViews[inputAccessor.bufferView];
				const tinygltf::Buffer &inputBuffer = model.buffers[inputBufferView.buffer];

				assert(inputAccessor.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT);
				assert(inputAccessor.type == TINYGLTF_TYPE_SCALAR);

				// Input (time) values
				samplerObject.input.resize(inputAccessor.count);

				const unsigned char *inputPtr = &inputBuffer.data[inputBufferView.byteOffset + inputAccessor.byteOffset];

				// Read input (time) values
				int stride = inputAccessor.ByteStride(inputBufferView);
				for (size_t i = 0; i < inputAccessor.count; ++i) {
					samplerObject.input[i] = *reinterpret_cast<const float*>(inputPtr + i * stride);
				}

				const tinygltf::Accessor &outputAccessor = model.accessors[sampler.output];
				const tinygltf::BufferView &outputBufferView = model.bufferViews[outputAccessor.bufferView];
				const tinygltf::Buffer &outputBuffer = model.buffers[outputBufferView.buffer];

				assert(outputAccessor.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT);

				const unsigned char *outputPtr = &outputBuffer.data[outputBufferView.byteOffset + outputAccessor.byteOffset];

				// Output values
				samplerObject.output.resize(outputAccessor.count);

				for (size_t i = 0; i < outputAccessor.count; ++i) {

					if (outputAccessor.type == TINYGLTF_TYPE_VEC3) {
						memcpy(&samplerObject.output[i], outputPtr + i * 3 * sizeof(float), 3 * sizeof(float));
					} else if (outputAccessor.type == TINYGLTF_TYPE_VEC4) {
						memcpy(&samplerObject.output[i], outputPtr + i * 4 * sizeof(float), 4 * sizeof(float));
					} else {
						std::cout << "Unsupport accessor type ..." << std::endl;
					}

				}

				animationObject.samplers.push_back(samplerObject);
			}

			animationObjects.push_back(animationObject);
		}
		return animationObjects;
	}

	void updateAnimation(
		const tinygltf::Model &model,
		const tinygltf::Animation &anim,
		const AnimationObject &animationObject,
		float time,
		std::vector<glm::mat4> &nodeTransforms)
	{
		// one loop length for the whole animation, so every channel wraps together
		float duration = 0.0f;
		for (const auto &s : animationObject.samplers)
			if (!s.input.empty()) duration = std::max(duration, s.input.back());
		float animationTime = fmod(time, duration);

		// accumulate transforms of multiple channels
		for (const auto &channel : anim.channels) {

			int targetNodeIndex = channel.target_node;
			const auto &sampler = anim.samplers[channel.sampler];

			// Keyframe times for the channel
			const std::vector<float> &times = animationObject.samplers[channel.sampler].input;
			const std::vector<glm::vec4> &values = animationObject.samplers[channel.sampler].output;

			// Find keyframe for getting animation data
			int keyframeIndex, nextKeyframeIndex;
			float t = 0.0f;
			if (animationTime <= times.front()) {
				keyframeIndex = nextKeyframeIndex = 0;
			} else if (animationTime >= times.back()) {
				keyframeIndex = nextKeyframeIndex = (int)times.size() - 1;
			} else {
				keyframeIndex = findKeyframeIndex(times, animationTime);
				nextKeyframeIndex = keyframeIndex + 1;
				float dt = times[nextKeyframeIndex] - times[keyframeIndex];
				if (dt > 0.0f) t = (animationTime - times[keyframeIndex]) / dt;
			}
			(void)sampler;

			// Interpolation for smooth animation
			if (channel.target_path == "translation") {
				glm::vec3 translation0 = glm::vec3(values[keyframeIndex]);
				glm::vec3 translation1 = glm::vec3(values[nextKeyframeIndex]);

				glm::vec3 translation = glm::mix(translation0, translation1, t);
				nodeTransforms[targetNodeIndex] = glm::translate(nodeTransforms[targetNodeIndex], translation);
			} else if (channel.target_path == "rotation") {
				const glm::vec4 &r0 = values[keyframeIndex], &r1 = values[nextKeyframeIndex];
				glm::quat rotation0(r0.w, r0.x, r0.y, r0.z);   // glTF stores x, y, z, w
				glm::quat rotation1(r1.w, r1.x, r1.y, r1.z);

				glm::quat rotation = glm::normalize(glm::slerp(rotation0, rotation1, t));
				nodeTransforms[targetNodeIndex] *= glm::mat4_cast(rotation);
			} else if (channel.target_path == "scale") {
				glm::vec3 scale0 = glm::vec3(values[keyframeIndex]);
				glm::vec3 scale1 = glm::vec3(values[nextKeyframeIndex]);

				glm::vec3 scale = glm::mix(scale0, scale1, t);
				nodeTransforms[targetNodeIndex] = glm::scale(nodeTransforms[targetNodeIndex], scale);
			}
		}
	}

	void updateSkinning(const std::vector<glm::mat4> &nodeTransforms) {
		
		// Recompute joint matrices
		for (size_t i = 0; i < skinObjects.size() && i < model.skins.size(); ++i) {
			const tinygltf::Skin &skin = model.skins[i];
			SkinObject &skinObject = skinObjects[i];

			for (size_t j = 0; j < skin.joints.size(); ++j) {
				int jointNodeIndex = skin.joints[j];
				skinObject.globalJointTransforms[j] = nodeTransforms[jointNodeIndex];
				skinObject.jointMatrices[j] =
					skinObject.globalJointTransforms[j] * skinObject.inverseBindMatrices[j];
			}
		}
	}

	void update(float time) {

		if (model.animations.size() > 0 && model.skins.size() > 0) {
			const tinygltf::Animation &animation = model.animations[0];
			const AnimationObject &animationObject = animationObjects[0];
			
			std::vector<bool> animated(model.nodes.size(), false);
			for (const auto &channel : animation.channels) animated[channel.target_node] = true;
			std::vector<glm::mat4> nodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			for (size_t i = 0; i < model.nodes.size(); ++i)
				if (!animated[i]) nodeTransforms[i] = getNodeTransform(model.nodes[i]);
			updateAnimation(model, animation, animationObject, time, nodeTransforms);
			
			std::vector<glm::mat4> globalTransforms(model.nodes.size(), glm::mat4(1.0f));
			for (int rootNodeIndex : model.scenes[model.defaultScene].nodes) {
				computeGlobalNodeTransform(model, nodeTransforms, rootNodeIndex,
					glm::mat4(1.0f), globalTransforms);
			}

			updateSkinning(globalTransforms);
		}
	}

	bool loadModel(tinygltf::Model &model, const char *filename) {
		tinygltf::TinyGLTF loader;
		std::string err;
		std::string warn;

		bool res = loader.LoadASCIIFromFile(&model, &err, &warn, filename);
		if (!warn.empty()) {
			std::cout << "WARN: " << warn << std::endl;
		}

		if (!err.empty()) {
			std::cout << "ERR: " << err << std::endl;
		}

		if (!res)
			std::cout << "Failed to load glTF: " << filename << std::endl;
		else
			std::cout << "Loaded glTF: " << filename << std::endl;

		return res;
	}

	void initialize(glm::vec3 position, float rotationY, float scale) {
		// manta placement
		this->position = position;
		this->rotationY = rotationY;
		this->scale = scale;

		// Modify your path if needed
		if (!loadModel(model, "../final/assets/manta/Manta_ray.gltf")) {
			return;
		}

		// Prepare buffers for rendering
		primitiveObjects = bindModel(model);

		// Prepare joint matrices
		skinObjects = prepareSkinning(model);

		// Prepare animation data
		animationObjects = prepareAnimation(model);

		// Create and compile our GLSL program from the shaders
		programID = LoadShadersFromFile("../final/shader/manta.vert", "../final/shader/manta.frag");
		if (programID == 0)
		{
			std::cerr << "Failed to load shaders." << std::endl;
		}

		// Get a handle for GLSL variables
		mvpMatrixID = glGetUniformLocation(programID, "MVP");
		jointMatricesID = glGetUniformLocation(programID, "jointMatrices");
		modelMatrixID = glGetUniformLocation(programID, "M");
		baseColorID = glGetUniformLocation(programID, "baseColor");
		cameraPositionID = glGetUniformLocation(programID, "cameraPosition");
		waterColorID = glGetUniformLocation(programID, "waterColor");
		
		lightDirectionID = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		lightVPID = glGetUniformLocation(programID, "lightVP");
		shadowMapID = glGetUniformLocation(programID, "shadowMap");

		// depth shaders
		depthProgramID = LoadShadersFromFile("../final/shader/mantaDepth.vert", "../final/shader/depth.frag");
		if (depthProgramID == 0) {
			std::cerr << "Failed to load depth shaders." << std::endl;
		}
		depthMVPID = glGetUniformLocation(depthProgramID, "lightMVP");
		depthJointMatricesID = glGetUniformLocation(depthProgramID, "jointMatrices");
	}

	void bindMesh(std::vector<PrimitiveObject> &primitiveObjects,
				tinygltf::Model &model, tinygltf::Mesh &mesh) {

		std::map<int, GLuint> vbos;
		for (size_t i = 0; i < model.bufferViews.size(); ++i) {
			const tinygltf::BufferView &bufferView = model.bufferViews[i];

			int target = bufferView.target;

			if (bufferView.target == 0) {
				// The bufferView with target == 0 in our model refers to 
				// the skinning weights, for 25 joints, each 4x4 matrix (16 floats), totaling to 400 floats or 1600 bytes. 
				// So it is considered safe to skip the warning.
				//std::cout << "WARN: bufferView.target is zero" << std::endl;
				continue;
			}

			const tinygltf::Buffer &buffer = model.buffers[bufferView.buffer];
			GLuint vbo;
			glGenBuffers(1, &vbo);
			glBindBuffer(target, vbo);
			glBufferData(target, bufferView.byteLength,
						&buffer.data.at(0) + bufferView.byteOffset, GL_STATIC_DRAW);

			vbos[i] = vbo;
		}

		// Each mesh can contain several primitives (or parts), each we need to
		// bind to an OpenGL vertex array object
		for (size_t i = 0; i < mesh.primitives.size(); ++i) {

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor = model.accessors[primitive.indices];

			GLuint vao;
			glGenVertexArrays(1, &vao);
			glBindVertexArray(vao);

			for (auto &attrib : primitive.attributes) {
				tinygltf::Accessor accessor = model.accessors[attrib.second];
				int byteStride =
					accessor.ByteStride(model.bufferViews[accessor.bufferView]);
				glBindBuffer(GL_ARRAY_BUFFER, vbos[accessor.bufferView]);

				int size = 1;
				if (accessor.type != TINYGLTF_TYPE_SCALAR) {
					size = accessor.type;
				}

				int vaa = -1;
				if (attrib.first.compare("POSITION") == 0) vaa = 0;
				if (attrib.first.compare("NORMAL") == 0) vaa = 1;
				if (attrib.first.compare("TEXCOORD_0") == 0) vaa = 2;
				if (attrib.first.compare("JOINTS_0") == 0) vaa = 3;
				if (attrib.first.compare("WEIGHTS_0") == 0) vaa = 4;
				if (vaa > -1) {
					glEnableVertexAttribArray(vaa);
					glVertexAttribPointer(vaa, size, accessor.componentType,
										accessor.normalized ? GL_TRUE : GL_FALSE,
										byteStride, BUFFER_OFFSET(accessor.byteOffset));
				} else {
					std::cout << "vaa missing: " << attrib.first << std::endl;
				}
			}

			// Record VAO for later use
			PrimitiveObject primitiveObject;
			primitiveObject.vao = vao;
			primitiveObject.vbos = vbos;
			primitiveObjects.push_back(primitiveObject);

			glBindVertexArray(0);
		}
	}

	void bindModelNodes(std::vector<PrimitiveObject> &primitiveObjects,
						tinygltf::Model &model,
						tinygltf::Node &node) {
		// Bind buffers for the current mesh at the node
		if ((node.mesh >= 0) && (node.mesh < (int)model.meshes.size())) {
			bindMesh(primitiveObjects, model, model.meshes[node.mesh]);
		}

		// Recursive into children nodes
		for (size_t i = 0; i < node.children.size(); i++) {
			assert((node.children[i] >= 0) && (node.children[i] < (int)model.nodes.size()));
			bindModelNodes(primitiveObjects, model, model.nodes[node.children[i]]);
		}
	}

	std::vector<PrimitiveObject> bindModel(tinygltf::Model &model) {
		std::vector<PrimitiveObject> primitiveObjects;

		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (size_t i = 0; i < scene.nodes.size(); ++i) {
			assert((scene.nodes[i] >= 0) && (scene.nodes[i] < (int)model.nodes.size()));
			bindModelNodes(primitiveObjects, model, model.nodes[scene.nodes[i]]);
		}

		return primitiveObjects;
	}

	void drawMesh(const std::vector<PrimitiveObject> &primitiveObjects,
				tinygltf::Model &model, tinygltf::Mesh &mesh) {

		for (size_t i = 0; i < mesh.primitives.size(); ++i)
		{
			GLuint vao = primitiveObjects[i].vao;
			std::map<int, GLuint> vbos = primitiveObjects[i].vbos;

			glBindVertexArray(vao);

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor = model.accessors[primitive.indices];

			// Manta colour conversion to display value rather than GLTF
			glm::vec3 baseColor(1.0f);
			if (primitive.material >= 0) {
				const std::vector<double> &f = model.materials[primitive.material].pbrMetallicRoughness.baseColorFactor;
				baseColor = glm::pow(glm::vec3((float)f[0], (float)f[1], (float)f[2]), glm::vec3(1.0f / 2.2f));
			}
			if (!drawingDepth) glUniform3fv(baseColorID, 1, &baseColor[0]);

			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, vbos.at(indexAccessor.bufferView));

			glDrawElements(primitive.mode, (GLsizei)indexAccessor.count,
						indexAccessor.componentType,
						BUFFER_OFFSET(indexAccessor.byteOffset));

			glBindVertexArray(0);
		}
	}

	void drawModelNodes(const std::vector<PrimitiveObject>& primitiveObjects,
						tinygltf::Model &model, tinygltf::Node &node) {
		// Draw the mesh at the node, and recursively do so for children nodes
		if ((node.mesh >= 0) && (node.mesh < (int)model.meshes.size())) {
			drawMesh(primitiveObjects, model, model.meshes[node.mesh]);
		}
		for (size_t i = 0; i < node.children.size(); i++) {
			drawModelNodes(primitiveObjects, model, model.nodes[node.children[i]]);
		}
	}

	void drawModel(const std::vector<PrimitiveObject>& primitiveObjects,
				tinygltf::Model &model) {
		// Draw all nodes
		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (size_t i = 0; i < scene.nodes.size(); ++i) {
			drawModelNodes(primitiveObjects, model, model.nodes[scene.nodes[i]]);
		}
	}
	
	// save manta movements for render and depth render
	glm::mat4 getModelMatrix(float time) {
		glm::vec3 hover = position + glm::vec3(0.0f, 0.15f * std::sin(time * 1.2f), 0.0f);
		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, hover);
		modelMatrix = glm::rotate(modelMatrix, rotationY + 0.08f * std::sin(time * 0.5f), glm::vec3(0.0f, 1.0f, 0.0f));
		modelMatrix = glm::rotate(modelMatrix, bank, glm::vec3(0.0f, 0.0f, 1.0f));
		modelMatrix = glm::scale(modelMatrix, glm::vec3(scale));
		return modelMatrix;
	}
	
	// draw manta from light direction
	void renderDepth(glm::mat4 lightVP, float time) {
		glUseProgram(depthProgramID);

		glm::mat4 lightMVP = lightVP * getModelMatrix(time);
		glUniformMatrix4fv(depthMVPID, 1, GL_FALSE, &lightMVP[0][0]);

		if (!skinObjects.empty()) {
			const std::vector<glm::mat4> &jointMatrices = skinObjects[0].jointMatrices;
			glUniformMatrix4fv(depthJointMatricesID, (GLsizei)jointMatrices.size(), GL_FALSE,
				glm::value_ptr(jointMatrices[0]));
		}

		drawingDepth = true;
		drawModel(primitiveObjects, model);
		drawingDepth = false;
	}

	void render(glm::mat4 cameraMatrix, glm::mat4 lightVP, GLuint shadowTex, float time) {
		glUseProgram(programID);
		
		// manta movements
		glm::mat4 modelMatrix = getModelMatrix(time);

		// Set camera
		glm::mat4 mvp = cameraMatrix * modelMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
		glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);

		// Set animation data for linear blend skinning in shader
		if (!skinObjects.empty()) {
			const std::vector<glm::mat4> &jointMatrices = skinObjects[0].jointMatrices;
			glUniformMatrix4fv(jointMatricesID, (GLsizei)jointMatrices.size(), GL_FALSE,
				glm::value_ptr(jointMatrices[0]));
		}

		// Fog data
		glUniform3fv(cameraPositionID, 1, &eye_center[0]);
		glUniform3fv(waterColorID, 1, &waterColor[0]);

		// shadow map
		glUniform3fv(lightDirectionID, 1, &lightDirection[0]);
		glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);
		glUniformMatrix4fv(lightVPID, 1, GL_FALSE, &lightVP[0][0]);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, shadowTex);
		glUniform1i(shadowMapID, 1);
		
		// Draw the GLTF model
		glDisable(GL_CULL_FACE);
		drawModel(primitiveObjects, model);
		glEnable(GL_CULL_FACE);
	}

	void cleanup() {
		for (const PrimitiveObject &primitiveObject : primitiveObjects) {
			glDeleteVertexArrays(1, &primitiveObject.vao);
		}
		// delete all primitives
		if (!primitiveObjects.empty()) {
			for (const auto &vbo : primitiveObjects[0].vbos) glDeleteBuffers(1, &vbo.second);
		}
		glDeleteProgram(programID);
		glDeleteProgram(depthProgramID);
	}
};

#include "pathtracer.h"

// SSAO step 2, a quad covering the whole screen, for each
// pixel it reads the depth and normal maps and estimates an occlusion value
struct SSAOPass {
	// two triangles covering the screen space
	GLfloat vertex_buffer_data[12] = {
		-1.0f, -1.0f,   
		1.0f, -1.0f,   
		1.0f,  1.0f,
		
		-1.0f, -1.0f,   
		1.0f,  1.0f,  
		-1.0f,  1.0f,
	};

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;

	// Shader variable IDs
	GLuint depthMapID;
	GLuint normalMapID;
	GLuint invVPID;
	GLuint cameraPositionID;
	GLuint texelSizeID;
	GLuint focalLengthID;
	GLuint programID;

	void initialize() {
		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(vertex_buffer_data), vertex_buffer_data, GL_STATIC_DRAW);

		programID = LoadShadersFromFile("../final/shader/screen.vert", "../final/shader/ssao.frag");
		if (programID == 0) {
			std::cerr << "Failed to load SSAO shaders." << std::endl;
		}
		depthMapID = glGetUniformLocation(programID, "depthMap");
		normalMapID = glGetUniformLocation(programID, "normalMap");
		invVPID = glGetUniformLocation(programID, "invVP");
		cameraPositionID = glGetUniformLocation(programID, "cameraPosition");
		texelSizeID = glGetUniformLocation(programID, "texelSize");
		focalLengthID = glGetUniformLocation(programID, "focalLength");
	}

	void render(glm::mat4 vp, float focalLength) {
		glUseProgram(programID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);

		// rebuild pixels position from the depth
		glm::mat4 invVP = glm::inverse(vp);
		glUniformMatrix4fv(invVPID, 1, GL_FALSE, &invVP[0][0]);
		glUniform3fv(cameraPositionID, 1, &eye_center[0]);
		glUniform2f(texelSizeID, 1.0f / screenWidth, 1.0f / screenHeight);
		glUniform1f(focalLengthID, focalLength);

		// depth map on 0, normal map on 1
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, sceneDepthTexture);
		glUniform1i(depthMapID, 0);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, sceneNormalTexture);
		glUniform1i(normalMapID, 1);

		glDrawArrays(GL_TRIANGLES, 0, 6);

		glDisableVertexAttribArray(0);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		glDeleteProgram(programID);
	}
};

// Draw SSAO as postprocessing, with bloom and occlusion
struct PostPass {
	GLfloat vertex_buffer_data[12] = {
		-1.0f, -1.0f,   
		1.0f, -1.0f,   
		1.0f,  1.0f,
		
		-1.0f, -1.0f,   
		1.0f,  1.0f,  
		-1.0f,  1.0f,
	};

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;

	// Shader variable IDs
	GLuint sceneTextureID;
	GLuint ssaoTextureID;
	GLuint texelSizeID;
	GLuint thresholdID;
	GLuint intensityID;
	GLuint useSSAOID;
	GLuint useBloomID;
	GLuint ptIndirectTextureID;
	GLuint ptGlassTextureID;
	GLuint radianceTextureID;
	GLuint albedoTextureID;
	GLuint maskTextureID;
	GLuint normalTextureID;
	GLuint depthTextureID;
	GLuint invVPID;
	GLuint cameraPositionID;
	GLuint waterColorID;
	GLuint usePTID;
	GLuint programID;

	void initialize() {
		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(vertex_buffer_data), vertex_buffer_data, GL_STATIC_DRAW);

		programID = LoadShadersFromFile("../final/shader/screen.vert", "../final/shader/post.frag");
		if (programID == 0) {
			std::cerr << "Failed to load post-processing shaders." << std::endl;
		}
		sceneTextureID = glGetUniformLocation(programID, "sceneTexture");
		ssaoTextureID = glGetUniformLocation(programID, "ssaoTexture");
		texelSizeID = glGetUniformLocation(programID, "texelSize");
		thresholdID = glGetUniformLocation(programID, "threshold");
		intensityID = glGetUniformLocation(programID, "intensity");
		useSSAOID = glGetUniformLocation(programID, "useSSAO");
		useBloomID = glGetUniformLocation(programID, "useBloom");
		ptIndirectTextureID = glGetUniformLocation(programID, "ptIndirectTexture");
		ptGlassTextureID = glGetUniformLocation(programID, "ptGlassTexture");
		radianceTextureID = glGetUniformLocation(programID, "radianceTexture");
		albedoTextureID = glGetUniformLocation(programID, "albedoTexture");
		maskTextureID = glGetUniformLocation(programID, "maskTexture");
		normalTextureID = glGetUniformLocation(programID, "normalTexture");
		depthTextureID = glGetUniformLocation(programID, "depthTexture");
		invVPID = glGetUniformLocation(programID, "invVP");
		cameraPositionID = glGetUniformLocation(programID, "cameraPosition");
		waterColorID = glGetUniformLocation(programID, "waterColor");
		usePTID = glGetUniformLocation(programID, "usePT");
	}

	void render(glm::mat4 vp) {
		glUseProgram(programID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);

		glUniform2f(texelSizeID, 1.0f / screenWidth, 1.0f / screenHeight);
		glUniform1f(thresholdID, bloomThreshold);
		glUniform1f(intensityID, bloomIntensity);
		glUniform1i(useSSAOID, useSSAO ? 1 : 0);
		glUniform1i(useBloomID, useBloom ? 1 : 0);

		// scene colour on 0, occlusion on 1
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, sceneColorTexture);
		glUniform1i(sceneTextureID, 0);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, ssaoTexture);
		glUniform1i(ssaoTextureID, 1);

		// path tracing results with all scene targets for implementation
		glm::mat4 invVP = glm::inverse(vp);
		glUniformMatrix4fv(invVPID, 1, GL_FALSE, &invVP[0][0]);
		glUniform3fv(cameraPositionID, 1, &eye_center[0]);
		glUniform3fv(waterColorID, 1, &waterColor[0]);
		glUniform1i(usePTID, pathTracing ? 1 : 0);
		GLuint textures[7] = { ptIndirectTexture, ptGlassTexture, sceneRadianceTexture, sceneAlbedoTexture,
							   sceneMaskTexture, sceneNormalTexture, sceneDepthTexture };
		GLuint samplerIDs[7] = { ptIndirectTextureID, ptGlassTextureID, radianceTextureID, albedoTextureID,
								 maskTextureID, normalTextureID, depthTextureID };
		for (int i = 0; i < 7; ++i) {
			glActiveTexture(GL_TEXTURE2 + i);
			glBindTexture(GL_TEXTURE_2D, textures[i]);
			glUniform1i(samplerIDs[i], 2 + i);
		}
		
		glDrawArrays(GL_TRIANGLES, 0, 6);

		glDisableVertexAttribArray(0);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		glDeleteProgram(programID);
	}
};

int main(void)
{
	// Initialise GLFW
	if (!glfwInit())
	{
		std::cerr << "Failed to initialize GLFW." << std::endl;
		return -1;
	}

	glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
	glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
	glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); // For MacOS
	glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

	// Open a window and create its OpenGL context
	window = glfwCreateWindow(windowWidth, windowHeight, "Seabed tile", NULL, NULL);
	if (window == NULL)
	{
		std::cerr << "Failed to open a GLFW window." << std::endl;
		glfwTerminate();
		return -1;
	}
	glfwMakeContextCurrent(window);

	// Ensure we can capture the escape key being pressed below
	glfwSetInputMode(window, GLFW_STICKY_KEYS, GL_TRUE);
	glfwSetKeyCallback(window, key_callback);

	// Load OpenGL functions, gladLoadGL returns the loaded version, 0 on error.
	int version = gladLoadGL(glfwGetProcAddress);
	if (version == 0)
	{
		std::cerr << "Failed to initialize OpenGL context." << std::endl;
		return -1;
	}

	// open water background
	glClearColor(waterColor.r, waterColor.g, waterColor.b, 0.0f);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);
	
	createShadowMap();
	
	// camera view and SSAO result
	glfwGetFramebufferSize(window, &screenWidth, &screenHeight);
	createSceneFramebuffer();
	createSSAOFramebuffer();
	SSAOPass ssaoPass;
	ssaoPass.initialize();
	PostPass postPass;
	postPass.initialize();

	// create the scene with repeating tiles
	SeabedTile tile;
	tile.initialize(glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(TILE_SIZE * 0.5f, 1.0f, TILE_SIZE * 0.5f));

	Road road;
	road.initialize(glm::vec3(0.0f, 0.01f, 0.0f), glm::vec3(TILE_SIZE * 0.5f, 1.0f, ROAD_HALF_WIDTH));

	const float KIT_SCALE = 2.0f;
	Model rockBig, rockSmall, seaArch, seaweedTall, seaweedBush, coralBranch, coralTube, chest, crab, jellyfish, bubbles;
	rockBig.initialize("../final/assets/props/sea_rock_big/sea_rock_big.gltf", "sea_rock_big", KIT_SCALE);
	rockSmall.initialize("../final/assets/props/sea_rock_small/sea_rock_small.gltf", "sea_rock_small", KIT_SCALE);
	seaArch.initialize("../final/assets/props/sea_arch/sea_arch.gltf", "sea_arch", KIT_SCALE);
	seaweedTall.initialize("../final/assets/props/seaweed_tall/seaweed_tall.gltf", "seaweed_tall", KIT_SCALE);
	seaweedBush.initialize("../final/assets/props/seaweed_bush/seaweed_bush.gltf", "seaweed_bush", KIT_SCALE);
	coralBranch.initialize("../final/assets/props/coral_branch/coral_branch.gltf", "coral_branch", KIT_SCALE);
	coralTube.initialize("../final/assets/props/coral_tube/coral_tube.gltf", "coral_tube", KIT_SCALE);
	chest.initialize("../final/assets/props/treasure_chest/treasure_chest.gltf", "treasure_chest", KIT_SCALE);
	crab.initialize("../final/assets/props/crab/crab.gltf", "crab", KIT_SCALE);
	jellyfish.initialize("../final/assets/props/jellyfish/jellyfish.gltf", "jellyfish", KIT_SCALE);
	bubbles.initialize("../final/assets/props/bubbles/bubbles.gltf", "bubbles", KIT_SCALE);
	
	// jellyfish glow, which is affected by bloom
	jellyfish.emission = glm::vec3(0.6f, 0.4f, 0.7f);
	
	// bubbles refract light with 1 refractive index
	// do not include glowing jellyfish for tracing
	bubbles.ior = AIR_IOR;
	bubbles.excludeFromGI = 1;
	jellyfish.excludeFromGI = 1;
	
	rockBig.solid = true;
	rockSmall.solid = true;
	seaArch.solid = true;
	chest.solid = true;
	crab.solid = true;
	jellyfish.solid = true;
	
	BusStop busStop;
	busStop.initialize(glm::vec3(0.0f, 0.0f, 5.0f), 3.14159265f);
	
	// collision for bus
	const std::vector<Collider> busStopColliders = {
		{ -0.65f, 5.2f, 0.75f, 0.0f, 2.5f },
		{  0.65f, 5.2f, 0.75f, 0.0f, 2.5f },
		{ -1.8f,  4.6f, 0.45f, 0.0f, 3.8f },
	};
	const float mantaRadius = 1.0f;
	const float mantaHalfHeight = 0.4f;
	
	// Bus initial scene
	Bus bus;
	bus.initialize(glm::vec3(-1.0f, 0.0f, 1.6f), 0.0f);
	bool busLoaded = true;
	float busSpeed = 0.0f;
	float introTime = 0.0f;
	const float busWait = 1.5f;
	const float busAcceleration = 3.0f;
	const float busMaxSpeed = 15.0f;
	const float busUnloadDistance = 55.0f;
	
	// uses same triangles as busStop
	PathTracer pathTracer;
	pathTracer.initialize(busStop);
	
	const glm::vec3 mantaStart(5.0f, 1.5f, 8.0f);
	const float mantaStartYaw = -1.5708f;
	MantaRay manta;
	manta.initialize(mantaStart, mantaStartYaw, 0.3f);
	float mantaSpeed = 0.0f;
	float mantaAnimationTime = 0.0f;
	
	// Camera setup
	glm::vec3 mantaForward(std::sin(mantaStartYaw), 0.0f, std::cos(mantaStartYaw));
	eye_center = mantaStart - mantaForward * followDistance + glm::vec3(0.0f, followHeight, 0.0f);
	lookat = mantaStart + glm::vec3(0.0f, 0.5f, 0.0f);
	glm::mat4 viewMatrix, projectionMatrix;
	projectionMatrix = glm::perspective(glm::radians(FoV), (float)windowWidth / windowHeight, zNear, zFar);

	std::cout << "Manta: Up/Down swim forwards/backwards, Left/Right turn, W/S rise/sink\n"
			  << "C: free camera on/off (arrow keys then move the camera), R: reset, Esc: quit\n" 
	          << "B: bloom on/off, O: SSAO on/off, T : path tracing on/off" << std::endl;

	// Time and frame rate tracking (lab 4)
	static double lastTime = glfwGetTime();
	float fTime = 0.0f;
	unsigned long frames = 0;

	do
	{
		double currentTime = glfwGetTime();
		float deltaTime = float(currentTime - lastTime);
		lastTime = currentTime;

		if (resetRequested) {
			resetRequested = false;
			manta.position = mantaStart;
			manta.rotationY = mantaStartYaw;
			manta.bank = 0.0f;
			mantaSpeed = 0.0f;
		}
		
		if (busLoaded) {
			introTime += deltaTime;
			if (introTime > busWait) {
				busSpeed = std::min(busSpeed + busAcceleration * deltaTime, busMaxSpeed);
				bus.position.x -= busSpeed * deltaTime;
			}
			if (glm::length(bus.position - eye_center) > busUnloadDistance) {
				bus.cleanup();
				busLoaded = false;
				introPlaying = false;
				std::cout << "Missed the last bus... you can swim now" << std::endl;
			}
		}

		// Manta controls
		float turnInput = 0.0f, moveInput = 0.0f, climbInput = 0.0f;
		if (!freeCamera && !introPlaying) {
			if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) turnInput += 1.0f;
			if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) turnInput -= 1.0f;
			if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) moveInput += 1.0f;
			if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) moveInput -= 0.5f;
			if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) climbInput += 1.0f;
			if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) climbInput -= 1.0f;
		}
		// no instant stop
		float ease = std::min(1.0f, deltaTime * 3.0f);
		mantaSpeed += (moveInput * mantaMaxSpeed - mantaSpeed) * ease;
		manta.rotationY += turnInput * mantaTurnSpeed * deltaTime;
		manta.bank += (-turnInput * 0.35f - manta.bank) * ease;
		mantaForward = glm::vec3(std::sin(manta.rotationY), 0.0f, std::cos(manta.rotationY));
		manta.position += mantaForward * mantaSpeed * deltaTime;
		float groundHeight = seabedHeight(manta.position.x, manta.position.z);
		manta.position.y = glm::clamp(manta.position.y + climbInput * mantaClimbSpeed * deltaTime, 
			groundHeight + 0.8f, groundHeight + 8.0f);

		// collision movement
		auto pushOut = [&](const Collider &c) {
			if (manta.position.y - mantaHalfHeight > c.top || manta.position.y + mantaHalfHeight < c.bottom) return;
			glm::vec2 away(manta.position.x - c.x, manta.position.z - c.z);
			float distance = glm::length(away);
			float minDistance = c.radius + mantaRadius;
			if (distance >= minDistance) return;
			if (distance < 1e-4f) away = glm::vec2(-mantaForward.x, -mantaForward.z), distance = 1.0f;
			glm::vec2 edge = glm::vec2(c.x, c.z) + away / distance * minDistance;
			manta.position.x = edge.x;
			manta.position.z = edge.y;
		};
		for (const Collider &c : colliders) pushOut(c);
		for (const Collider &c : busStopColliders) pushOut(c);
		
		// camera does not follow movement directly, eases into movement instead
		if (!freeCamera) {
			glm::vec3 target = manta.position - mantaForward * followDistance + glm::vec3(0.0f, followHeight, 0.0f);
			eye_center += (target - eye_center) * std::min(1.0f, deltaTime * 4.0f);
			eye_center.y = std::max(eye_center.y, seabedHeight(eye_center.x, eye_center.z) + 0.5f);
			lookat = manta.position + mantaForward * 2.0f + glm::vec3(0.0f, 0.5f, 0.0f);
		}
		
		viewMatrix = glm::lookAt(eye_center, lookat, up);
		glm::mat4 vp = projectionMatrix * viewMatrix;
		
		mantaAnimationTime += deltaTime * (1.0f + 1.5f * std::fabs(mantaSpeed) / mantaMaxSpeed);
		manta.update(mantaAnimationTime);
		
		// light view and projection, unlike lab 3 it is a direction light instead of a 
		// point. Covers 70 by 70 m area around manta position
		// center snapped to a whole texel for better light rendering
		glm::vec3 viewForward = lookat - eye_center;
		viewForward.y = 0.0f;
		if (glm::length(viewForward) > 1e-4f) viewForward = glm::normalize(viewForward);
		glm::vec3 shadowCentre = eye_center + viewForward * 15.0f;
		glm::mat4 lightView = glm::lookAt(glm::vec3(0.0f), lightDirection, lightUp);
		glm::vec3 centre = glm::vec3(lightView * glm::vec4(shadowCentre, 1.0f));
		float texel = 2.0f * shadowHalfSize / shadowMapWidth;
		centre.x = std::floor(centre.x / texel) * texel;
		centre.y = std::floor(centre.y / texel) * texel;
		glm::mat4 lightProjection = glm::ortho(centre.x - shadowHalfSize, centre.x + shadowHalfSize,
		centre.y - shadowHalfSize, centre.y + shadowHalfSize,
		-centre.z - shadowDepthRange, -centre.z + shadowDepthRange);
		glm::mat4 lightVP = lightProjection * lightView;
		
		// infinite scene code, moves the tiles so there are always tiles surrounding the camera
		int centreX = (int)std::floor(eye_center.x / TILE_SIZE + 0.5f);
		int centreZ = (int)std::floor(eye_center.z / TILE_SIZE + 0.5f);
		
		// light space projection for objects and shadows
		auto drawScene = [&](bool depthPass)
		{
			for (int i = centreX - TILE_RADIUS; i <= centreX + TILE_RADIUS; ++i) {
				for (int j = centreZ - TILE_RADIUS; j <= centreZ + TILE_RADIUS; ++j) {
					tile.position = glm::vec3(i * TILE_SIZE, 0.0f, j * TILE_SIZE);
					if (depthPass) tile.renderDepth(lightVP);
					else tile.render(vp, lightVP, shadowTexture);
				}
				// The road runs along x through z = 0, one piece per tile column
				road.position = glm::vec3(i * TILE_SIZE, 0.01f, 0.0f);
				if (!depthPass) road.render(vp, lightVP, shadowTexture);
			}
		
			// place objects on each tile, repeating objects through a has so the tiles stay
			// the same on the infinite scale
			for (int i = centreX - TILE_RADIUS; i <= centreX + TILE_RADIUS; ++i) {
				for (int j = centreZ - TILE_RADIUS; j <= centreZ + TILE_RADIUS; ++j) {
					int k = 0;
					auto R = [&]() { return hash01(i, j, k++); };
					auto randomX = [&]() { return (i + R() - 0.5f) * TILE_SIZE; };
					auto randomZ = [&]() { return (j + R() - 0.5f) * TILE_SIZE; };
					// keep road empty
					const float clear = FLAT_HALF_WIDTH + 2.0f;
				
					// randomly place number of objects with random position, upright rotation and scale
					// on each etile
					auto scatter = [&](Model &m, int count, float minScale, float maxScale, float sink, float extraClear) {
						for (int n = 0; n < count; ++n) {
							float x = randomX(), z = randomZ(), yaw = R() * 6.2832f;
							float scale = minScale + (maxScale - minScale) * R();
							if (std::fabs(z) > clear + extraClear) placeOnSeabed(m, vp, lightVP, depthPass, x, z, yaw, scale, sink);
						}
					};
					scatter(rockBig,     (int)(R() * 2.0f), 0.8f, 1.3f, 0.10f, 1.0f);
					scatter(rockSmall,   (int)(R() * 4.0f), 0.7f, 1.5f, 0.10f, 0.0f);
					// sink the seaweed, bush and branch into the ground
					scatter(seaweedTall, 2 + (int)(R() * 5.0f), 0.5f, 1.8f, 0.09f, 0.0f);
					scatter(seaweedBush, 1 + (int)(R() * 4.0f), 0.5f, 1.6f, 0.13f, 0.0f);
					scatter(coralBranch, 1 + (int)(R() * 4.0f), 0.5f, 1.8f, 0.14f, 0.0f);
					scatter(coralTube,   (int)(R() * 3.0f), 0.8f, 1.4f, 0.02f, 0.0f);
					scatter(seaArch,     R() < 0.10f ? 1 : 0, 0.9f, 1.2f, 0.05f, 3.0f);
					scatter(chest,       R() < 0.12f ? 1 : 0, 1.0f, 1.0f, 0.05f, 0.0f);
					scatter(crab,        R() < 0.20f ? 1 : 0, 0.9f, 1.1f, 0.00f, 0.0f);

					// bubble streams, moving up from the ground
					int streams = (int)(R() * 3.0f);
					for (int n = 0; n < streams; ++n) {
						float x = randomX(), z = randomZ(), phase = R(), scale = 1.0f + 0.5f * R();
						if (std::fabs(z) <= clear) continue;
						const float riseSpeed = 0.8f, riseHeight = 6.0f;
						float columnHeight = bubbles.size * scale;
						float cycle = (riseHeight + columnHeight) / riseSpeed;
						for (int copy = 0; copy < 2; ++copy) {
							float t = std::fmod((float)currentTime / cycle + phase + 0.5f * copy, 1.0f);
							float rise = t * (riseHeight + columnHeight) - columnHeight;
							float fade = 1.0f - glm::smoothstep(0.8f, 1.0f, t);
							float sway = 0.15f * std::sin((float)currentTime * 1.5f + 6.2832f * phase + copy);
							if (fade > 0.01f)
								placeModel(bubbles, vp, lightVP, depthPass, x + sway, 
									seabedHeight(x, z) + rise, z, 6.2832f * phase, scale * fade);
						}
					}

					// floating jellyfish
					if (R() < 0.40f) {
						float x = randomX(), z = randomZ(), yaw = R() * 6.2832f;
						float height = 2.0f + 3.0f * R(), phase = R() * 6.2832f;
						float y = seabedHeight(x, z) + height + 0.4f * std::sin((float)currentTime * 0.8f + phase);
						if (std::fabs(z) > clear) placeModel(jellyfish, vp, lightVP, depthPass, 
							x, y, z, yaw + 0.2f * (float)currentTime, 1.0f);
					}
				}
			}
			if (depthPass) busStop.renderDepth(lightVP);
			else busStop.render(vp, lightVP, shadowTexture);
			
			if (busLoaded) {
				if (depthPass) bus.renderDepth(lightVP);
				else bus.render(vp, lightVP, shadowTexture);
			}
			
			if (depthPass) busStop.renderDepth(lightVP);
			else busStop.render(vp, lightVP, shadowTexture);
		
			if (depthPass) manta.renderDepth(lightVP, (float)currentTime);
			else manta.render(vp, lightVP, shadowTexture, (float)currentTime);
		};

		// First pass, from the light scene
		glBindFramebuffer(GL_FRAMEBUFFER, shadowFBO);
		glViewport(0, 0, shadowMapWidth, shadowMapHeight);
		glClear(GL_DEPTH_BUFFER_BIT);
		// cast shadows from both sides on thin faces
		glDisable(GL_CULL_FACE);
		drawScene(true);
		glEnable(GL_CULL_FACE);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		// Second pass, from the camera into scene textures
		// and not the screen
		glBindFramebuffer(GL_FRAMEBUFFER, sceneFBO);
		glViewport(0, 0, screenWidth, screenHeight);
		// clear each render target to water colour for the image,
		// and 0 for the rest so nothing is drawn
		const GLfloat waterClear[4] = { waterColor.r, waterColor.g, waterColor.b, 0.0f };
		const GLfloat zero[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		glClearBufferfv(GL_COLOR, 0, waterClear);
		for (int i = 1; i < 5; ++i) glClearBufferfv(GL_COLOR, i, zero);
		glClear(GL_DEPTH_BUFFER_BIT);
		// list the decorations for the path tracer
		placedModels.clear();
		recordPlacedModels = pathTracing;
		colliders.clear();
		recordColliders = true;
		drawScene(false);
		recordPlacedModels = false;
		recordColliders = false;
		
		if (pathTracing) {
			pathTracer.setScene(placedModels, manta, (float)currentTime, eye_center);
			pathTracer.trace(vp, eye_center);
		} else {
			pathTracer.resetHistory();
		}
		
		// Third pass, SSAO step 2 occlusion for every pixel, from the depth and normal maps
		glDisable(GL_DEPTH_TEST);
		glBindFramebuffer(GL_FRAMEBUFFER, ssaoFBO);
		float focalLength = projectionMatrix[1][1] * screenHeight * 0.5f;   // pixels per metre at 1 m
		ssaoPass.render(vp, focalLength);

		// Fourth pass, to the screen with SSAO step 3, occlusion and bloom
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		int fbWidth, fbHeight;
		glfwGetFramebufferSize(window, &fbWidth, &fbHeight);
		glViewport(0, 0, fbWidth, fbHeight);
		postPass.render(vp);
		glEnable(GL_DEPTH_TEST);
		
		// FPS tracking
		frames++;
		fTime += deltaTime;
		if (fTime > 2.0f) {
			float fps = frames / fTime;
			frames = 0;
			fTime = 0;

			std::stringstream stream;
			stream << std::fixed << std::setprecision(2) << "Seabed tile | Frames per second (FPS): " << fps;
			if (pathTracing) stream << " | path tracing " << std::setprecision(0) << ptMilliseconds << " ms";
			glfwSetWindowTitle(window, stream.str().c_str());
		}

		// Swap buffers
		glfwSwapBuffers(window);
		glfwPollEvents();

	} // Check if the ESC key was pressed or the window was closed
	while (!glfwWindowShouldClose(window));

	// Clean up
	tile.cleanup();
	road.cleanup();
	busStop.cleanup();
	if (busLoaded) bus.cleanup();
	rockBig.cleanup();
	rockSmall.cleanup();
	seaArch.cleanup();
	seaweedTall.cleanup();
	seaweedBush.cleanup();
	coralBranch.cleanup();
	coralTube.cleanup();
	chest.cleanup();
	crab.cleanup();
	jellyfish.cleanup();
	bubbles.cleanup();
	manta.cleanup();
	glDeleteFramebuffers(1, &shadowFBO);
	glDeleteTextures(1, &shadowTexture);
	ssaoPass.cleanup();
	postPass.cleanup();
	glDeleteFramebuffers(1, &sceneFBO);
	glDeleteFramebuffers(1, &ssaoFBO);
	glDeleteTextures(1, &ssaoTexture);
	glDeleteTextures(1, &sceneColorTexture);
	glDeleteTextures(1, &sceneDepthTexture);
	glDeleteTextures(1, &sceneNormalTexture);
	glDeleteTextures(1, &sceneAlbedoTexture);
	glDeleteTextures(1, &sceneMaskTexture);
	glDeleteTextures(1, &sceneRadianceTexture);
	pathTracer.cleanup();

	// Close OpenGL window and terminate GLFW
	glfwTerminate();

	return 0;
}

// Is called whenever a key is pressed/released via GLFW
static void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode)
{
	bool pressed = (action == GLFW_PRESS || action == GLFW_REPEAT);
	glm::vec3 forward(std::sin(cameraYaw), 0.0f, std::cos(cameraYaw));

	if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
		glfwSetWindowShouldClose(window, GL_TRUE);
	if (introPlaying) return;
	
	if (key == GLFW_KEY_C && action == GLFW_PRESS)
	{
		freeCamera = !freeCamera;
		if (freeCamera)
		{
			glm::vec3 d = glm::normalize(lookat - eye_center);
			cameraYaw = std::atan2(d.x, d.z);
			cameraPitch = std::asin(d.y);
		}
		std::cout << (freeCamera ? "free camera" : "following manta") << std::endl;
	}
	if (key == GLFW_KEY_R && action == GLFW_PRESS)
	{
		resetRequested = true;
		freeCamera = false;
	}
	
	// switch the effects off and on, to compare
	if (key == GLFW_KEY_B && action == GLFW_PRESS)
	{
		useBloom = !useBloom;
		std::cout << "bloom " << (useBloom ? "on" : "off") << std::endl;
	}
	if (key == GLFW_KEY_O && action == GLFW_PRESS)
	{
		useSSAO = !useSSAO;
		std::cout << "SSAO " << (useSSAO ? "on" : "off") << std::endl;
	}
	if (key == GLFW_KEY_T && action == GLFW_PRESS)
	{
		pathTracing = !pathTracing;
		std::cout << "path tracing " << (pathTracing ? "on" : "off") << std::endl;
	}

	// arrow keys move the camera only in free-camera mode
	if (!freeCamera) return;
	
	if (key == GLFW_KEY_UP && pressed)
	{
		eye_center += forward * moveStep;
	}
	if (key == GLFW_KEY_DOWN && pressed)
	{
		eye_center -= forward * moveStep;
	}
	if (key == GLFW_KEY_LEFT && pressed)
	{
		cameraYaw += turnStep;
	}
	if (key == GLFW_KEY_RIGHT && pressed)
	{
		cameraYaw -= turnStep;
	}
	updateLookat();
}