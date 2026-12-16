#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <render/shader.h>

#include <vector>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cmath>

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

static const float TILE_SIZE = 16.0f;
static const int TILE_RADIUS = 3;
static const float ROAD_HALF_WIDTH = 3.2f;
static const glm::vec3 waterColor(0.12f, 0.36f, 0.45f);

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

// Ground tile
struct SeabedTile {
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
		4.0f, 0.0f,
		4.0f, 4.0f,
		0.0f, 4.0f,
	};
	
	GLuint index_buffer_data[12] = {
		0, 2, 1,
		0, 3, 2,

		0, 1, 2,
		0, 2, 3,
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

	void initialize(glm::vec3 position, glm::vec3 scale) {
		this->position = position;
		this->scale = scale;

		// Create array and buffer objects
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

		textureID = LoadTexture("../final/assets/sand.jpg");
	}

	void render(glm::mat4 cameraMatrix) {
		glUseProgram(programID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(2);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, 0);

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

		// Set textureSampler to use texture unit 0
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glUniform1i(textureSamplerID, 0);
		
		glDrawElements(GL_TRIANGLES, 12, GL_UNSIGNED_INT, (void *)0);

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

		textureID = LoadTexture("../final/assets/road.jpg");
	}

	void render(glm::mat4 cameraMatrix) {
		glUseProgram(programID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(2);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::scale(modelMatrix, scale);

		glm::mat4 mvp = cameraMatrix * modelMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
		
		glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
		glUniform3fv(cameraPositionID, 1, &eye_center[0]);
		glUniform3fv(waterColorID, 1, &waterColor[0]);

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

	// Background: open water
	glClearColor(waterColor.r, waterColor.g, waterColor.b, 0.0f);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);

	// Create the scene: one 16 m x 16 m tile with a road along x through its centre
	SeabedTile tile;
	tile.initialize(glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(TILE_SIZE * 0.5f, 1.0f, TILE_SIZE * 0.5f));

	Road road;
	road.initialize(glm::vec3(0.0f, 0.01f, 0.0f), glm::vec3(TILE_SIZE * 0.5f, 1.0f, ROAD_HALF_WIDTH));

	// Camera setup
	updateLookat();
	glm::mat4 viewMatrix, projectionMatrix;
	projectionMatrix = glm::perspective(glm::radians(FoV), (float)windowWidth / windowHeight, zNear, zFar);

	std::cout << "Up/Down: move forwards/backwards, Left/Right: turn, R: reset camera, Esc: quit" << std::endl;

	// Time and frame rate tracking (lab 4)
	static double lastTime = glfwGetTime();
	float fTime = 0.0f;
	unsigned long frames = 0;

	do
	{
		double currentTime = glfwGetTime();
		float deltaTime = float(currentTime - lastTime);
		lastTime = currentTime;

		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		viewMatrix = glm::lookAt(eye_center, lookat, up);
		glm::mat4 vp = projectionMatrix * viewMatrix;
		
		// infinite scene code, moves the tiles so there are always tiles surrounding the camera
		int centreX = (int)std::floor(eye_center.x / TILE_SIZE + 0.5f);
		int centreZ = (int)std::floor(eye_center.z / TILE_SIZE + 0.5f);
		for (int i = centreX - TILE_RADIUS; i <= centreX + TILE_RADIUS; ++i) {
			for (int j = centreZ - TILE_RADIUS; j <= centreZ + TILE_RADIUS; ++j) {
				tile.position = glm::vec3(i * TILE_SIZE, 0.0f, j * TILE_SIZE);
				tile.render(vp);
			}
			// The road runs along x through z = 0, one piece per tile column
			road.position = glm::vec3(i * TILE_SIZE, 0.01f, 0.0f);
			road.render(vp);
		}
		//tile.render(vp);
		//road.render(vp);

		// FPS tracking
		frames++;
		fTime += deltaTime;
		if (fTime > 2.0f) {
			float fps = frames / fTime;
			frames = 0;
			fTime = 0;

			std::stringstream stream;
			stream << std::fixed << std::setprecision(2) << "Seabed tile | Frames per second (FPS): " << fps;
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

	// Close OpenGL window and terminate GLFW
	glfwTerminate();

	return 0;
}

// Is called whenever a key is pressed/released via GLFW
static void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode)
{
	bool pressed = (action == GLFW_PRESS || action == GLFW_REPEAT);
	glm::vec3 forward(std::sin(cameraYaw), 0.0f, std::cos(cameraYaw));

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
	if (key == GLFW_KEY_R && action == GLFW_PRESS)
	{
		eye_center = glm::vec3(0.0f, 4.0f, -14.0f);
		cameraYaw = 0.0f;
		cameraPitch = -0.25f;
	}
	updateLookat();

	if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
		glfwSetWindowShouldClose(window, GL_TRUE);
}