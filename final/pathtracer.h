// Path tracing, glass refraction for the bubbles and bus stop glass, and
// diffuse interreflection, traced on the CPU and blended with the OpenGL image.
//
// Method
// 1. OpenGL draws the scene into textures (colour, normal, depth, surface colour,
// trace mask (for efficiency) and the light on each surface.
// 
// 2. The CPU traces glass at half resolution, following a random path through it.
// the path either reflects or refracts randomly. When the path reaches a surface, it
// is lit similar to the rest of the scene. Bounce light is performed at a quarter
// resolution of the scene. For all pixels with a mask 1 and no glass, diffuse it
// in a random direction around its normal to the next surface. Average these paths
// with the previous frames result on the same surface, to remove noise over time.
// 
// 3. Add bounced light to each surface's own light and lay the glass colour over
// the glass
//
// Every ray is tested against every object, against all the objects faces.
// Each object has a bounding box to check the object only when a ray passes through
// it.

#pragma once
#include <thread>
#include <chrono>

// refractive index of materials
static const float WATER_IOR = 1.33f;
static const float GLASS_IOR = 1.5f;
static const float AIR_IOR = 1.0f;

// different resolutions for each diffuse
static const int PT_SCALE = 4;
static const int PT_GLASS_SCALE = 2;
// number of bounces
static const int PT_BOUNCES = 2;
// how far the bounce checks
static const float PT_BOUNCE_RANGE = 8.0f;
// do not include decorations outside the current scene
static const float PT_SCENE_RADIUS = 30.0f;
// frame history for averaging
static const float PT_HISTORY = 0.85f;

enum { PT_ALL, PT_OPAQUE, PT_GLASS };

// Where a ray hit, and what it hit
struct PTHit {
	float t;
	glm::vec3 normal;
	glm::vec3 faceNormal;
	glm::vec3 color;
	glm::vec3 emission;
	// 0 = opaque, otherwise the inside's index of refraction
	float ior;
};

// Random number generator for paths
struct PTRandom {
	unsigned int state;
	PTRandom(unsigned int seed) : state(seed * 747796405u + 2891336453u) {}
	float next() {
		state ^= state << 13;
		state ^= state >> 17;
		state ^= state << 5;
		return (state & 0xffffff) / 16777216.0f;
	}
};

// A triangle mesh with a bounding box, testing every triangle
struct PTMesh {
	std::vector<glm::vec3> p0, p1, p2;
	std::vector<glm::vec3> n0, n1, n2;
	std::vector<glm::vec3> color;
	glm::vec3 lo = glm::vec3(1e30f), hi = glm::vec3(-1e30f);

	void clear() {
		p0.clear(); p1.clear(); p2.clear(); n0.clear(); n1.clear(); n2.clear(); color.clear();
		lo = glm::vec3(1e30f);
		hi = glm::vec3(-1e30f);
	}

	void addTriangle(glm::vec3 a, glm::vec3 b, glm::vec3 c,
	                 glm::vec3 na, glm::vec3 nb, glm::vec3 nc, glm::vec3 col) {
		p0.push_back(a); p1.push_back(b); p2.push_back(c);
		n0.push_back(na); n1.push_back(nb); n2.push_back(nc);
		color.push_back(col);
		lo = glm::min(lo, glm::min(a, glm::min(b, c)));
		hi = glm::max(hi, glm::max(a, glm::max(b, c)));
	}

	// Moller-Trumbore ray triangle test against every triangle
	bool intersect(const glm::vec3 &o, const glm::vec3 &d, float &tMax, PTHit *hit, bool anyHit) const {
		bool found = false;
		for (size_t i = 0; i < p0.size(); ++i) {
			glm::vec3 e1 = p1[i] - p0[i], e2 = p2[i] - p0[i];
			glm::vec3 pv = glm::cross(d, e2);
			float det = glm::dot(e1, pv);
			if (std::fabs(det) < 1e-12f) continue;
			float inv = 1.0f / det;
			glm::vec3 tv = o - p0[i];
			float u = glm::dot(tv, pv) * inv;
			if (u < 0.0f || u > 1.0f) continue;
			glm::vec3 qv = glm::cross(tv, e1);
			float v = glm::dot(d, qv) * inv;
			if (v < 0.0f || u + v > 1.0f) continue;
			float t = glm::dot(e2, qv) * inv;
			if (t <= 1e-4f || t >= tMax) continue;
			tMax = t;
			found = true;
			if (anyHit) return true;
			if (hit) {
				glm::vec3 face = glm::normalize(glm::cross(e1, e2));
				glm::vec3 n = n0[i] * (1.0f - u - v) + n1[i] * u + n2[i] * v;
				hit->t = t;
				hit->faceNormal = face;
				hit->normal = glm::dot(n, n) > 1e-12f ? glm::normalize(n) : face;
				hit->color = color[i];
			}
		}
		return found;
	}
};

// Ray against a box, check if the ray enters a bounding box
static bool ptHitBox(const glm::vec3 &lo, const glm::vec3 &hi, const glm::vec3 &o, const glm::vec3 &d, float tMax) {
	float enter = 0.0f, exit = tMax;
	for (int k = 0; k < 3; ++k) {
		float inv = 1.0f / (std::fabs(d[k]) > 1e-12f ? d[k] : 1e-12f);
		float t0 = (lo[k] - o[k]) * inv, t1 = (hi[k] - o[k]) * inv;
		if (t0 > t1) std::swap(t0, t1);
		enter = std::max(enter, t0);
		exit = std::min(exit, t1);
		if (enter > exit) return false;
	}
	return true;
}

// Reads parts of a glTF object (positions, normals, joints, weights, indices)
static glm::vec4 ptReadAccessor(const tinygltf::Model &model, int accessorIndex, size_t i) {
	const tinygltf::Accessor &a = model.accessors[accessorIndex];
	const tinygltf::BufferView &view = model.bufferViews[a.bufferView];
	const unsigned char *p = model.buffers[view.buffer].data.data() + view.byteOffset + a.byteOffset
		+ i * a.ByteStride(view);
	int components = (a.type == TINYGLTF_TYPE_SCALAR) ? 1 : a.type;
	int size = tinygltf::GetComponentSizeInBytes(a.componentType);
	glm::vec4 out(0.0f);
	for (int c = 0; c < components && c < 4; ++c) {
		const unsigned char *q = p + c * size;
		float value = 0.0f;
		if (a.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT) {
			memcpy(&value, q, sizeof(float));
		} else if (a.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) {
			value = (float)*q;
			if (a.normalized) value /= 255.0f;
		} else if (a.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) {
			unsigned short s; memcpy(&s, q, sizeof(s));
			value = (float)s;
			if (a.normalized) value /= 65535.0f;
		} else if (a.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT) {
			unsigned int u; memcpy(&u, q, sizeof(u));
			value = (float)u;
		}
		out[c] = value;
	}
	return out;
}

// Find the display colour of material
static glm::vec3 ptMaterialColor(const tinygltf::Model &model, const tinygltf::Primitive &primitive) {
	if (primitive.material < 0) return glm::vec3(1.0f);
	const std::vector<double> &f = model.materials[primitive.material].pbrMetallicRoughness.baseColorFactor;
	return glm::pow(glm::vec3((float)f[0], (float)f[1], (float)f[2]), glm::vec3(1.0f / 2.2f));
}

// The triangles of a decoration model
static void ptAddModelNode(PTMesh &mesh, const tinygltf::Model &model, int nodeIndex, const glm::mat4 &transform) {
	const tinygltf::Node &node = model.nodes[nodeIndex];
	glm::mat3 normalMatrix(transform);
	if (node.mesh >= 0) {
		for (const tinygltf::Primitive &primitive : model.meshes[node.mesh].primitives) {
			int positions = primitive.attributes.at("POSITION");
			int normals = primitive.attributes.count("NORMAL") ? primitive.attributes.at("NORMAL") : -1;
			glm::vec3 col = ptMaterialColor(model, primitive);
			size_t count = model.accessors[primitive.indices].count;
			for (size_t k = 0; k + 2 < count; k += 3) {
				glm::vec3 p[3], n[3];
				for (int c = 0; c < 3; ++c) {
					int v = (int)ptReadAccessor(model, primitive.indices, k + c).x;
					p[c] = glm::vec3(transform * glm::vec4(glm::vec3(ptReadAccessor(model, positions, v)), 1.0f));
					n[c] = normals >= 0 ? glm::normalize(normalMatrix * glm::vec3(ptReadAccessor(model, normals, v)))
						: glm::vec3(0.0f);
				}
				mesh.addTriangle(p[0], p[1], p[2], n[0], n[1], n[2], col);
			}
		}
	}
	for (int child : node.children) ptAddModelNode(mesh, model, child, transform);
}

// Object in the path tracer
struct PTObject {
	const PTMesh *mesh;
	glm::mat4 matrix, inverse;
	// bounding box
	glm::vec3 lo, hi;
	float ior;
	glm::vec3 emission;
};

struct PathTracer {
	int width, height;
	int glassWidth, glassHeight;

	// Scene pass results
	std::vector<float> depthPixels;
	std::vector<glm::vec3> normalPixels;
	std::vector<float> maskPixels;

	// Current and previous results
	std::vector<glm::vec4> indirect, prevIndirect;
	std::vector<glm::vec4> glass, prevGlass;
	glm::mat4 prevVP;
	bool hasHistory = false;
	unsigned int frameIndex = 0;

	// Geometry
	std::map<const Model *, PTMesh> modelMeshes;
	PTMesh busStopMesh, busGlassMesh;
	PTMesh mantaMesh;
	std::vector<PTObject> objects;
	
	std::vector<unsigned char> sandImage, roadImage;
	int sandW, sandH, roadW, roadH;

	void initialize(BusStop &busStop) {
		width = screenWidth / PT_SCALE;
		height = screenHeight / PT_SCALE;
		glassWidth = screenWidth / PT_GLASS_SCALE;
		glassHeight = screenHeight / PT_GLASS_SCALE;
		indirect.assign(width * height, glm::vec4(0.0f, 0.0f, 0.0f, -1.0f));
		prevIndirect = indirect;
		glass.assign(glassWidth * glassHeight, glm::vec4(0.0f));
		prevGlass = glass;

		// Linear filter to make full size again
		ptIndirectTexture = createResultTexture(width, height);
		ptGlassTexture = createResultTexture(glassWidth, glassHeight);

		// Only calculate bus stop once, as it never moves
		glm::mat4 M = glm::translate(glm::mat4(1.0f), busStop.position)
		            * glm::rotate(glm::mat4(1.0f), busStop.rotationY, glm::vec3(0.0f, 1.0f, 0.0f));
		glm::mat3 N(M);
		const glm::vec3 glassColor(0.55f, 0.75f, 0.8f);
		const std::vector<GLfloat> &v = busStop.vertex_buffer_data;
		const std::vector<GLfloat> &n = busStop.normal_buffer_data;
		const std::vector<GLfloat> &c = busStop.color_buffer_data;
		for (size_t i = 0; i + 8 < v.size(); i += 9) {
			glm::vec3 p[3], nn[3];
			for (int k = 0; k < 3; ++k) {
				p[k] = glm::vec3(M * glm::vec4(v[i + 3 * k], v[i + 3 * k + 1], v[i + 3 * k + 2], 1.0f));
				nn[k] = glm::normalize(N * glm::vec3(n[i + 3 * k], n[i + 3 * k + 1], n[i + 3 * k + 2]));
			}
			glm::vec3 col(c[i], c[i + 1], c[i + 2]);
			if (glm::length(col - glassColor) < 1e-3f) busGlassMesh.addTriangle(p[0], p[1], p[2], nn[0], nn[1], nn[2], col);
			else busStopMesh.addTriangle(p[0], p[1], p[2], nn[0], nn[1], nn[2], col);
		}

		loadImage("../final/assets/sand.jpg", sandImage, sandW, sandH);
		loadImage("../final/assets/road.jpg", roadImage, roadW, roadH);
	}

	GLuint createResultTexture(int w, int h) {
		GLuint texture;
		glGenTextures(1, &texture);
		glBindTexture(GL_TEXTURE_2D, texture);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_FLOAT, NULL);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_2D, 0);
		return texture;
	}

	void loadImage(const char *path, std::vector<unsigned char> &image, int &w, int &h) {
		int channels;
		unsigned char *data = stbi_load(path, &w, &h, &channels, 4);
		if (!data) {
			std::cout << "Failed to load texture " << path << std::endl;
			w = h = 1;
			image.assign(4, 255);
			return;
		}
		image.assign(data, data + w * h * 4);
		stbi_image_free(data);
	}

	glm::vec3 sampleImage(const std::vector<unsigned char> &image, int w, int h, float u, float v) const {
		u -= std::floor(u);
		v -= std::floor(v);
		int x = std::min((int)(u * w), w - 1), y = std::min((int)(v * h), h - 1);
		const unsigned char *p = &image[(y * w + x) * 4];
		return glm::vec3(p[0], p[1], p[2]) / 255.0f;
	}

	// Find the list of objects for current frame
	void addObject(const PTMesh &mesh, const glm::mat4 &matrix, float ior, glm::vec3 emission) {
		PTObject object;
		object.mesh = &mesh;
		object.matrix = matrix;
		object.inverse = glm::inverse(matrix);
		object.ior = ior;
		object.emission = emission;
		object.lo = glm::vec3(1e30f);
		object.hi = glm::vec3(-1e30f);
		for (int c = 0; c < 8; ++c) {
			glm::vec3 corner((c & 1) ? mesh.hi.x : mesh.lo.x, (c & 2) ? mesh.hi.y : mesh.lo.y, (c & 4) ? mesh.hi.z : mesh.lo.z);
			glm::vec3 p = glm::vec3(matrix * glm::vec4(corner, 1.0f));
			object.lo = glm::min(object.lo, p);
			object.hi = glm::max(object.hi, p);
		}
		objects.push_back(object);
	}
	
	// Every decoration in the scene, with the bus and the manta
	void setScene(const std::vector<PlacedModel> &placed, MantaRay &manta, float time, glm::vec3 eye) {
		objects.clear();
		for (const PlacedModel &pm : placed) {
			glm::vec3 position = glm::vec3(pm.matrix[3]);
			if (glm::length(position - eye) > PT_SCENE_RADIUS) continue;
			PTMesh &mesh = modelMeshes[pm.model];
			if (mesh.p0.empty()) ptAddModelNode(mesh, pm.model->model, pm.model->objectNode, pm.model->baseMatrix);
			addObject(mesh, pm.matrix, pm.model->ior, pm.model->emission);
		}
		addObject(busStopMesh, glm::mat4(1.0f), 0.0f, glm::vec3(0.0f));
		addObject(busGlassMesh, glm::mat4(1.0f), GLASS_IOR, glm::vec3(0.0f));
		setManta(manta, time);
		addObject(mantaMesh, glm::mat4(1.0f), 0.0f, glm::vec3(0.0f));
	}

	// The manta
	void setManta(MantaRay &manta, float time) {
		mantaMesh.clear();
		if (manta.skinObjects.empty()) return;
		const std::vector<glm::mat4> &joints = manta.skinObjects[0].jointMatrices;
		glm::mat4 M = manta.getModelMatrix(time);
		const tinygltf::Model &model = manta.model;
		for (const tinygltf::Mesh &m : model.meshes) {
			for (const tinygltf::Primitive &primitive : m.primitives) {
				int positions = primitive.attributes.at("POSITION");
				int normals = primitive.attributes.at("NORMAL");
				int jointIndices = primitive.attributes.at("JOINTS_0");
				int jointWeights = primitive.attributes.at("WEIGHTS_0");
				glm::vec3 col = ptMaterialColor(model, primitive);

				size_t vertexCount = model.accessors[positions].count;
				std::vector<glm::vec3> p(vertexCount), n(vertexCount);
				for (size_t v = 0; v < vertexCount; ++v) {
					glm::vec4 j = ptReadAccessor(model, jointIndices, v);
					glm::vec4 w = ptReadAccessor(model, jointWeights, v);
					glm::mat4 skin = w.x * joints[(int)j.x] + w.y * joints[(int)j.y]
					               + w.z * joints[(int)j.z] + w.w * joints[(int)j.w];
					p[v] = glm::vec3(M * skin * glm::vec4(glm::vec3(ptReadAccessor(model, positions, v)), 1.0f));
					n[v] = glm::normalize(glm::mat3(M) * glm::mat3(skin) * glm::vec3(ptReadAccessor(model, normals, v)));
				}
				size_t count = model.accessors[primitive.indices].count;
				for (size_t k = 0; k + 2 < count; k += 3) {
					int a = (int)ptReadAccessor(model, primitive.indices, k).x;
					int b = (int)ptReadAccessor(model, primitive.indices, k + 1).x;
					int c = (int)ptReadAccessor(model, primitive.indices, k + 2).x;
					mantaMesh.addTriangle(p[a], p[b], p[c], n[a], n[b], n[c], col);
				}
			}
		}
	}
	
	// RAY CHECKS, travel along each ray until it reaches the sea floor
	bool intersectTerrain(const glm::vec3 &o, const glm::vec3 &d, float tMax, float &tHit) const {
		const float maxHeight = 3.8f;
		float t = 0.0f;
		if (o.y > maxHeight) {
			if (d.y >= 0.0f) return false;
			t = (o.y - maxHeight) / -d.y;
		}
		float prevT = t;
		while (t < tMax) {
			glm::vec3 p = o + d * t;
			float above = p.y - seabedHeight(p.x, p.z);
			if (above < 0.0f) {
				float a = prevT, b = t;
				for (int i = 0; i < 10; ++i) {
					float m = 0.5f * (a + b);
					glm::vec3 q = o + d * m;
					if (q.y - seabedHeight(q.x, q.z) < 0.0f) b = m; else a = m;
				}
				tHit = b;
				return tHit < tMax;
			}
			if (p.y > maxHeight && d.y >= 0.0f) return false;
			prevT = t;
			t += std::max(0.05f, above * 0.5f);
		}
		return false;
	}

	// All hits for objects until the sea floor
	bool intersect(const glm::vec3 &o, const glm::vec3 &d, float &tMax, PTHit &hit, int mode, bool anyHit) const {
		bool found = false;
		if (mode != PT_GLASS) {
			float t;
			if (intersectTerrain(o, d, tMax, t)) {
				found = true;
				if (anyHit) return true;
				tMax = t;
				glm::vec3 p = o + d * t;
				float e = 0.25f;
				float dx = seabedHeight(p.x + e, p.z) - seabedHeight(p.x - e, p.z);
				float dz = seabedHeight(p.x, p.z + e) - seabedHeight(p.x, p.z - e);
				hit.t = t;
				hit.normal = hit.faceNormal = glm::normalize(glm::vec3(-dx, 2.0f * e, -dz));
				// last hit is either the road or the sand
				if (std::fabs(p.z) < ROAD_HALF_WIDTH)
					hit.color = sampleImage(roadImage, roadW, roadH, p.x / 8.0f, (p.z / ROAD_HALF_WIDTH + 1.0f) * 0.5f);
				else
					hit.color = sampleImage(sandImage, sandW, sandH, p.x / 4.0f, p.z / 4.0f);
				hit.emission = glm::vec3(0.0f);
				hit.ior = 0.0f;
			}
		}
		for (const PTObject &object : objects) {
			bool glass = object.ior > 0.0f;
			if ((mode == PT_OPAQUE && glass) || (mode == PT_GLASS && !glass)) continue;
			if (!ptHitBox(object.lo, object.hi, o, d, tMax)) continue;
			// move the ray into the objects own space (not normalised, so t stays the same)
			glm::vec3 lo = glm::vec3(object.inverse * glm::vec4(o, 1.0f));
			glm::vec3 ld = glm::mat3(object.inverse) * d;
			PTHit h;
			if (!object.mesh->intersect(lo, ld, tMax, anyHit ? nullptr : &h, anyHit)) continue;
			found = true;
			if (anyHit) return true;
			glm::mat3 N(object.matrix);
			hit = h;
			hit.normal = glm::normalize(N * h.normal);
			hit.faceNormal = glm::normalize(N * h.faceNormal);
			hit.ior = object.ior;
			hit.emission = object.emission;
		}
		return found;
	}

	// Check for occlusion between object and ray
	bool occluded(const glm::vec3 &p, const glm::vec3 &d) const {
		PTHit unused;
		float tMax = 1e3f;
		return intersect(p, d, tMax, unused, PT_OPAQUE, true);
	}
	
	// PATH TRACING, move in a random direction around n, but more likely to be 
	// close to n
	static glm::vec3 cosineDirection(const glm::vec3 &n, PTRandom &random) {
		glm::vec3 tangent = glm::normalize(glm::cross(std::fabs(n.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0), n));
		glm::vec3 bitangent = glm::cross(n, tangent);
		float phi = 6.2832f * random.next();
		float r2 = random.next();
		float s = std::sqrt(r2);
		return glm::normalize(tangent * (std::cos(phi) * s) + bitangent * (std::sin(phi) * s) + n * std::sqrt(1.0f - r2));
	}

	// Ray in open space
	glm::vec3 background(const glm::vec3 &d) const {
		float up = std::max(d.y, 0.0f);
		return glm::mix(waterColor, glm::vec3(0.6f, 0.85f, 0.95f), 0.7f * up * up);
	}
	
	// Light travelling from a surface from its path, using ambient sunlight/shadows + glow + light from other diffuse bounces
	glm::vec3 surfaceLight(const glm::vec3 &p, const PTHit &hit, const glm::vec3 &rayDir, int bounce, PTRandom &random) const {
		const glm::vec3 ambientLight(0.30f, 0.38f, 0.42f);
		glm::vec3 albedo = glm::pow(hit.color, glm::vec3(2.2f));
		glm::vec3 n = hit.normal;
		if (glm::dot(n, rayDir) > 0.0f) n = -n;
		glm::vec3 L = -lightDirection;
		float cosTheta = std::max(glm::dot(n, L), 0.0f);
		float shadow = 1.0f;
		if (cosTheta > 0.0f && occluded(p + n * 0.02f, L)) shadow = 0.2f;
		glm::vec3 light = albedo / 3.14159265f * lightIntensity * cosTheta * shadow + albedo * ambientLight;
		light += glm::pow(hit.emission, glm::vec3(2.2f));
		if (bounce < PT_BOUNCES) light += albedo * bounceLight(p + n * 0.02f, n, bounce + 1, random);
		return light;
	}
	
	// The light coming back is the estimated light from other surfaces from a random diffuse bounce
	glm::vec3 bounceLight(const glm::vec3 &p, const glm::vec3 &n, int bounce, PTRandom &random) const {
		glm::vec3 d = cosineDirection(n, random);
		PTHit hit;
		float tMax = PT_BOUNCE_RANGE;
		if (!intersect(p, d, tMax, hit, PT_ALL, false)) return glm::vec3(0.0f);
		if (hit.ior > 0.0f) return followGlass(p, d, hit, bounce, random, nullptr);
		return surfaceLight(p + d * hit.t, hit, d, bounce, random);
	}
	
	// Path tracing through glass using refractive index, shows how much light at the end as well as distance travelled
	glm::vec3 followGlass(glm::vec3 o, glm::vec3 d, PTHit hit, int bounce, PTRandom &random, float *pathLength) const {
		float length = hit.t;
		glm::vec3 tint(1.0f);
		for (int interface = 0; interface < 10; ++interface) {
			glm::vec3 p = o + d * hit.t;
			if (hit.ior <= 0.0f) {
				if (pathLength) *pathLength = length;
				return tint * surfaceLight(p, hit, d, bounce, random);
			}

			bool entering = glm::dot(d, hit.faceNormal) < 0.0f;
			glm::vec3 n = hit.normal;
			if (glm::dot(n, hit.faceNormal) < 0.0f) n = -n;
			if (!entering) n = -n;
			float n1 = entering ? WATER_IOR : hit.ior;
			float n2 = entering ? hit.ior : WATER_IOR;
			float eta = n1 / n2;
			float cosI = -glm::dot(d, n);
			float k = 1.0f - eta * eta * (1.0f - cosI * cosI);

			// Schlick's approximation of the Fresnel reflectance
			float r0 = (n1 - n2) / (n1 + n2);
			r0 *= r0;
			float cosT = k > 0.0f ? std::sqrt(k) : 0.0f;
			float c = (n1 > n2) ? cosT : cosI;
			float reflectance = (k < 0.0f) ? 1.0f : r0 + (1.0f - r0) * std::pow(1.0f - c, 5.0f);
			
			// reflect or refract based on refractive index
			if (random.next() < reflectance) {
				d = glm::reflect(d, n);
				o = p + n * 1e-3f;
			} else {
				d = glm::normalize(eta * d + (eta * cosI - cosT) * n);
				o = p - n * 1e-3f;
			}
			// slightly tint the glass
			if (hit.ior == GLASS_IOR) tint *= glm::vec3(0.94f, 0.98f, 0.98f);

			PTHit next;
			float tMax = 200.0f;
			if (!intersect(o, d, tMax, next, PT_ALL, false)) {
				if (pathLength) *pathLength = length + 60.0f;
				return tint * linearBackground(d);
			}
			length += next.t;
			hit = next;
		}
		if (pathLength) *pathLength = length;
		return tint * linearBackground(d);
	}

	glm::vec3 linearBackground(const glm::vec3 &d) const {
		return glm::pow(background(d), glm::vec3(2.2f));
	}

	// Display colour for a glass pixel
	glm::vec3 glassPixel(const glm::vec3 &eye, const glm::vec3 &d, const PTHit &glassHit, PTRandom &random) const {
		float pathLength = 0.0f;
		glm::vec3 light = followGlass(eye, d, glassHit, 1, random, &pathLength);
		glm::vec3 color = glm::pow(glm::clamp(light / (1.0f + light), 0.0f, 1.0f), glm::vec3(1.0f / 2.2f));
		float fog = std::exp(-std::pow(pathLength / 25.0f, 2.0f));
		return glm::mix(waterColor, color, fog);
	}

	// Trace for each frame
	void trace(glm::mat4 vp, glm::vec3 eye) {
		auto startTime = std::chrono::high_resolution_clock::now();

		// Depth, normal and mask of the scene
		depthPixels.resize(screenWidth * screenHeight);
		normalPixels.resize(screenWidth * screenHeight);
		maskPixels.resize(screenWidth * screenHeight);
		glPixelStorei(GL_PACK_ALIGNMENT, 1);
		glReadBuffer(GL_COLOR_ATTACHMENT1);
		glReadPixels(0, 0, screenWidth, screenHeight, GL_RGB, GL_FLOAT, normalPixels.data());
		glReadBuffer(GL_COLOR_ATTACHMENT3);
		glReadPixels(0, 0, screenWidth, screenHeight, GL_RED, GL_FLOAT, maskPixels.data());
		glReadBuffer(GL_COLOR_ATTACHMENT0);
		glReadPixels(0, 0, screenWidth, screenHeight, GL_DEPTH_COMPONENT, GL_FLOAT, depthPixels.data());

		glm::mat4 invVP = glm::inverse(vp);
		std::swap(indirect, prevIndirect);
		std::swap(glass, prevGlass);

		// Check where a point was in the previous frame
		auto previousIndex = [&](const glm::vec3 &p, int w, int h) {
			if (!hasHistory) return -1;
			glm::vec4 clip = prevVP * glm::vec4(p, 1.0f);
			if (clip.w <= 0.0f) return -1;
			float u = (clip.x / clip.w * 0.5f + 0.5f) * w, v = (clip.y / clip.w * 0.5f + 0.5f) * h;
			if (u < 0.0f || v < 0.0f || u >= w || v >= h) return -1;
			return (int)v * w + (int)u;
		};
		
		// Check the surface at each pixel position, false if no surface found
		auto surfaceAt = [&](int fx, int fy, glm::vec3 &P) {
			float depth = depthPixels[fy * screenWidth + fx];
			if (depth >= 1.0f) return false;
			glm::vec4 ndc((fx + 0.5f) / screenWidth * 2.0f - 1.0f, (fy + 0.5f) / screenHeight * 2.0f - 1.0f,
			              depth * 2.0f - 1.0f, 1.0f);
			glm::vec4 world = invVP * ndc;
			P = glm::vec3(world) / world.w;
			return true;
		};

		// Check if the camera hit glass
		auto glassInFront = [&](const glm::vec3 &P, PTHit &glassHit) {
			glm::vec3 d = glm::normalize(P - eye);
			float tMax = glm::length(P - eye) + 0.05f;
			return intersect(eye, d, tMax, glassHit, PT_GLASS, false);
		};
		
		// Use threads to check each glass hit, then the light bounces
		auto work = [&](int first, int step) {
			PTRandom random(frameIndex * 9781u + first * 6271u + 1u);

			// Refraction at half resolution
			for (int py = first; py < glassHeight; py += step) {
				for (int px = 0; px < glassWidth; ++px) {
					int index = py * glassWidth + px;
					glass[index] = glm::vec4(0.0f);
					glm::vec3 P;
					int fx = std::min(px * PT_GLASS_SCALE + PT_GLASS_SCALE / 2, screenWidth - 1);
					int fy = std::min(py * PT_GLASS_SCALE + PT_GLASS_SCALE / 2, screenHeight - 1);
					if (!surfaceAt(fx, fy, P)) continue;
					PTHit glassHit;
					if (!glassInFront(P, glassHit)) continue;
					glm::vec3 c = glassPixel(eye, glm::normalize(P - eye), glassHit, random);
					// average with previous frames at the same point
					int prev = previousIndex(P, glassWidth, glassHeight);
					if (prev >= 0 && prevGlass[prev].a > 0.5f) c = glm::mix(c, glm::vec3(prevGlass[prev]), PT_HISTORY);
					glass[index] = glm::vec4(c, 1.0f);
				}
			}

			// Diffuse interreflection at quarter resolution for pixels in the mask
			for (int py = first; py < height; py += step) {
				for (int px = 0; px < width; ++px) {
					int index = py * width + px;
					indirect[index] = glm::vec4(0.0f, 0.0f, 0.0f, -1.0f);
					glm::vec3 P;
					int fx = std::min(px * PT_SCALE + PT_SCALE / 2, screenWidth - 1);
					int fy = std::min(py * PT_SCALE + PT_SCALE / 2, screenHeight - 1);
					int full = fy * screenWidth + fx;
					if (maskPixels[full] < 0.5f || !surfaceAt(fx, fy, P)) continue;
					PTHit glassHit;
					if (glassInFront(P, glassHit)) continue;
					glm::vec3 N = normalPixels[full];
					if (glm::dot(N, N) < 1e-6f) continue;
					N = glm::normalize(N);
					float dist = glm::length(P - eye);

					glm::vec3 light = bounceLight(P + N * 0.02f, N, 1, random);

					// average with previous frames at the same surface with a minimum dist from camera
					int prev = previousIndex(P, width, height);
					if (prev >= 0) {
						glm::vec4 previous = prevIndirect[prev];
						if (previous.a > 0.0f && std::fabs(previous.a - dist) < 0.05f * dist + 0.2f)
							light = glm::mix(light, glm::vec3(previous), PT_HISTORY);
					}
					indirect[index] = glm::vec4(light, dist);
				}
			}
		};
		int threads = std::max(1u, std::thread::hardware_concurrency());
		std::vector<std::thread> pool;
		for (int i = 0; i < threads; ++i) pool.emplace_back(work, i, threads);
		for (std::thread &t : pool) t.join();

		// Send results
		glBindTexture(GL_TEXTURE_2D, ptIndirectTexture);
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_FLOAT, indirect.data());
		glBindTexture(GL_TEXTURE_2D, ptGlassTexture);
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, glassWidth, glassHeight, GL_RGBA, GL_FLOAT, glass.data());
		glBindTexture(GL_TEXTURE_2D, 0);

		prevVP = vp;
		hasHistory = true;
		frameIndex++;
		ptMilliseconds = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - startTime).count();
	}

	// After path tracing was off for a while, last frame's results are out of date
	void resetHistory() { hasHistory = false; }

	void cleanup() {
		glDeleteTextures(1, &ptIndirectTexture);
		glDeleteTextures(1, &ptGlassTexture);
	}
};