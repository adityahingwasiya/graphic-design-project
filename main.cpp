#include <GLFW/glfw3.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
};

float length(const Vec2& v) {
    return std::sqrt(v.x * v.x + v.y * v.y);
}

Vec2 normalize(const Vec2& v) {
    float len = length(v);
    if (len < 1e-6f) {
        return {1.0f, 0.0f};
    }
    return {v.x / len, v.y / len};
}

struct Vertex {
    float x, y;
    float u, v;
};

struct SplineSample {
    Vec2 pos;
    Vec2 tangent;
    Vec2 normal;
    float arcLength = 0.0f;
};

struct RibbonMesh {
    std::vector<SplineSample> samples;
    std::vector<Vertex> vertices;      // 2 vertices per sample: [2*i] = right (-N), [2*i+1] = left (+N)
    std::vector<unsigned int> indices; // Triangle list (6 indices per quad segment)
    Vec2 minBound{0.0f, 0.0f};
    Vec2 maxBound{1.0f, 1.0f};
    float totalLength = 0.0f;
};

struct Camera2D {
    Vec2 center{0.0f, 0.0f};
    float viewHeight = 10.0f;
    float defaultViewHeight = 10.0f;
    Vec2 defaultCenter{0.0f, 0.0f};
};

struct AppState {
    std::vector<Vec2> controlPoints;
    RibbonMesh mesh;
    Camera2D camera;

    float ribbonWidth = 0.6f;
    int subdivisions = 20;
    int texWidth = 1;
    int texHeight = 1;
    GLuint textureId = 0;

    // Display toggles
    bool showTexture = true;
    int wireframeMode = 1; // 0 = off, 1 = quad segments, 2 = triangles
    bool showSpline = true;
    bool showControlPoints = true;
    bool showGrid = true;
    bool tileUVByArcLength = true;

    // Interaction state
    bool dragging = false;
    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
    int winWidth = 1280;
    int winHeight = 800;

    GLFWwindow* window = nullptr;
};

std::string trimAndUnquote(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    std::string out = s.substr(start, end - start);
    if (out.size() >= 2 &&
        ((out.front() == '"' && out.back() == '"') ||
         (out.front() == '\'' && out.back() == '\''))) {
        out = out.substr(1, out.size() - 2);
    }
    return out;
}

bool loadPointsFile(const std::string& path, std::vector<Vec2>& outPoints, std::string& outError) {
    std::ifstream file(path);
    if (!file.is_open()) {
        outError = "Could not open points file: " + path;
        return false;
    }

    outPoints.clear();
    std::string line;
    int lineNum = 0;
    while (std::getline(file, line)) {
        ++lineNum;
        // Strip inline comments starting with '#' or '//'
        size_t hashPos = line.find('#');
        if (hashPos != std::string::npos) {
            line = line.substr(0, hashPos);
        }
        size_t slashPos = line.find("//");
        if (slashPos != std::string::npos) {
            line = line.substr(0, slashPos);
        }

        // Allow optional commas between coordinates
        for (char& ch : line) {
            if (ch == ',') {
                ch = ' ';
            }
        }

        std::istringstream iss(line);
        float x = 0.0f;
        float y = 0.0f;
        if (!(iss >> x)) {
            continue; // Empty / comment-only line
        }
        if (!(iss >> y)) {
            outError = "Invalid point on line " + std::to_string(lineNum) + " (expected: x y)";
            return false;
        }
        if (!std::isfinite(x) || !std::isfinite(y)) {
            outError = "Non-finite coordinate on line " + std::to_string(lineNum);
            return false;
        }

        // Skip consecutive duplicate control points to prevent zero-length segments
        if (!outPoints.empty() && length(Vec2{x, y} - outPoints.back()) < 1e-6f) {
            continue;
        }
        outPoints.push_back({x, y});
    }

    if (outPoints.size() < 2) {
        outError = "Points file must contain at least 2 distinct 2D points (found " +
                   std::to_string(outPoints.size()) + ").";
        return false;
    }
    return true;
}

bool loadTextureRGBA(const std::string& path, GLuint& outTexId, int& outW, int& outH, std::string& outError) {
    stbi_set_flip_vertically_on_load(1);
    int channels = 0;
    unsigned char* data = stbi_load(path.c_str(), &outW, &outH, &channels, 4);
    if (!data) {
        const char* reason = stbi_failure_reason();
        outError = "Failed to load texture '" + path + "'" +
                   (reason ? std::string(": ") + reason : ".");
        return false;
    }

    glGenTextures(1, &outTexId);
    glBindTexture(GL_TEXTURE_2D, outTexId);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, outW, outH, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
    glBindTexture(GL_TEXTURE_2D, 0);

    stbi_image_free(data);
    return true;
}

// Evaluates centripetal Catmull-Rom (alpha = 0.5) on segment [p1, p2] with u in [0, 1].
// Centripetal parameterization prevents cusps and self-loops on uneven control spacing.
Vec2 evalCentripetalCatmullRom(const Vec2& p0, const Vec2& p1, const Vec2& p2, const Vec2& p3, float u) {
    constexpr float alpha = 0.5f;
    auto knotStep = [alpha](const Vec2& a, const Vec2& b) -> float {
        float d = length(b - a);
        return std::max(std::pow(d, alpha), 1e-4f);
    };

    float t0 = 0.0f;
    float t1 = t0 + knotStep(p0, p1);
    float t2 = t1 + knotStep(p1, p2);
    float t3 = t2 + knotStep(p2, p3);

    float t = t1 + u * (t2 - t1);

    auto lerpPt = [](const Vec2& a, const Vec2& b, float ta, float tb, float tv) -> Vec2 {
        float denom = tb - ta;
        if (std::abs(denom) < 1e-6f) {
            return a;
        }
        float w = (tv - ta) / denom;
        return a * (1.0f - w) + b * w;
    };

    Vec2 A1 = lerpPt(p0, p1, t0, t1, t);
    Vec2 A2 = lerpPt(p1, p2, t1, t2, t);
    Vec2 A3 = lerpPt(p2, p3, t2, t3, t);

    Vec2 B1 = lerpPt(A1, A2, t0, t2, t);
    Vec2 B2 = lerpPt(A2, A3, t1, t3, t);

    return lerpPt(B1, B2, t1, t2, t);
}

Vec2 evalCentripetalTangent(const Vec2& p0, const Vec2& p1, const Vec2& p2, const Vec2& p3, float u) {
    constexpr float eps = 1e-3f;
    float u0 = std::max(0.0f, u - eps);
    float u1 = std::min(1.0f, u + eps);
    Vec2 a = evalCentripetalCatmullRom(p0, p1, p2, p3, u0);
    Vec2 b = evalCentripetalCatmullRom(p0, p1, p2, p3, u1);
    Vec2 delta = b - a;
    if (length(delta) < 1e-6f) {
        return normalize(p2 - p1);
    }
    return normalize(delta);
}

RibbonMesh buildSplineRibbon(const std::vector<Vec2>& pts, float width, int subdivisions,
                             int texW, int texH, bool tileByArcLength) {
    RibbonMesh mesh;
    if (pts.size() < 2) {
        return mesh;
    }

    // Build padded control point list with reflected phantom start/end points
    std::vector<Vec2> padded;
    padded.reserve(pts.size() + 2);
    padded.push_back(pts[0] * 2.0f - pts[1]);
    for (const Vec2& p : pts) {
        padded.push_back(p);
    }
    size_t n = pts.size();
    padded.push_back(pts[n - 1] * 2.0f - pts[n - 2]);

    int segCount = static_cast<int>(n) - 1;
    mesh.samples.reserve(static_cast<size_t>(segCount * subdivisions + 1));

    for (int seg = 0; seg < segCount; ++seg) {
        const Vec2& p0 = padded[seg];
        const Vec2& p1 = padded[seg + 1];
        const Vec2& p2 = padded[seg + 2];
        const Vec2& p3 = padded[seg + 3];

        int stepEnd = (seg == segCount - 1) ? subdivisions : (subdivisions - 1);
        for (int step = 0; step <= stepEnd; ++step) {
            float t = static_cast<float>(step) / static_cast<float>(subdivisions);
            Vec2 pos = evalCentripetalCatmullRom(p0, p1, p2, p3, t);
            Vec2 tan = evalCentripetalTangent(p0, p1, p2, p3, t);
            Vec2 norm{-tan.y, tan.x};

            SplineSample s;
            s.pos = pos;
            s.tangent = tan;
            s.normal = norm;
            if (!mesh.samples.empty()) {
                s.arcLength = mesh.samples.back().arcLength + length(pos - mesh.samples.back().pos);
            }
            mesh.samples.push_back(s);
        }
    }

    mesh.totalLength = mesh.samples.empty() ? 0.0f : mesh.samples.back().arcLength;
    float halfWidth = width * 0.5f;
    float texAspect = (texH > 0) ? (static_cast<float>(texW) / static_cast<float>(texH)) : 1.0f;
    float uRepeatLen = std::max(width * texAspect, 1e-5f);

    mesh.vertices.reserve(mesh.samples.size() * 2);
    mesh.minBound = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    mesh.maxBound = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};

    auto expandBounds = [&mesh](const Vec2& p) {
        mesh.minBound.x = std::min(mesh.minBound.x, p.x);
        mesh.minBound.y = std::min(mesh.minBound.y, p.y);
        mesh.maxBound.x = std::max(mesh.maxBound.x, p.x);
        mesh.maxBound.y = std::max(mesh.maxBound.y, p.y);
    };

    for (const Vec2& cp : pts) {
        expandBounds(cp);
    }

    for (size_t i = 0; i < mesh.samples.size(); ++i) {
        const SplineSample& s = mesh.samples[i];
        Vec2 rightPt = s.pos - s.normal * halfWidth;
        Vec2 leftPt  = s.pos + s.normal * halfWidth;

        expandBounds(rightPt);
        expandBounds(leftPt);

        float uCoord = 0.0f;
        if (tileByArcLength) {
            uCoord = s.arcLength / uRepeatLen;
        } else {
            uCoord = (mesh.totalLength > 1e-6f) ? (s.arcLength / mesh.totalLength) : 0.0f;
        }

        mesh.vertices.push_back({rightPt.x, rightPt.y, uCoord, 0.0f});
        mesh.vertices.push_back({leftPt.x,  leftPt.y,  uCoord, 1.0f});
    }

    if (mesh.samples.size() >= 2) {
        mesh.indices.reserve((mesh.samples.size() - 1) * 6);
        for (size_t i = 0; i + 1 < mesh.samples.size(); ++i) {
            unsigned int r0 = static_cast<unsigned int>(2 * i);
            unsigned int l0 = static_cast<unsigned int>(2 * i + 1);
            unsigned int r1 = static_cast<unsigned int>(2 * (i + 1));
            unsigned int l1 = static_cast<unsigned int>(2 * (i + 1) + 1);

            mesh.indices.push_back(r0);
            mesh.indices.push_back(l0);
            mesh.indices.push_back(l1);

            mesh.indices.push_back(r0);
            mesh.indices.push_back(l1);
            mesh.indices.push_back(r1);
        }
    }

    return mesh;
}

void fitCameraToMesh(AppState& state) {
    Vec2 span = state.mesh.maxBound - state.mesh.minBound;
    Vec2 mid = (state.mesh.minBound + state.mesh.maxBound) * 0.5f;

    float aspect = (state.winHeight > 0)
                       ? (static_cast<float>(state.winWidth) / static_cast<float>(state.winHeight))
                       : 1.6f;

    float paddedH = std::max(span.y * 1.35f, 1e-3f);
    float paddedW = std::max(span.x * 1.25f, 1e-3f);
    float heightFromWidth = paddedW / std::max(aspect, 0.1f);

    state.camera.defaultViewHeight = std::max(paddedH, heightFromWidth);
    state.camera.defaultCenter = mid;
    state.camera.viewHeight = state.camera.defaultViewHeight;
    state.camera.center = state.camera.defaultCenter;
}

void getOrthoBounds(const AppState& state, float& left, float& right, float& bottom, float& top) {
    float aspect = (state.winHeight > 0)
                       ? (static_cast<float>(state.winWidth) / static_cast<float>(state.winHeight))
                       : 1.6f;
    float halfH = state.camera.viewHeight * 0.5f;
    float halfW = halfH * aspect;
    left = state.camera.center.x - halfW;
    right = state.camera.center.x + halfW;
    bottom = state.camera.center.y - halfH;
    top = state.camera.center.y + halfH;
}

Vec2 screenToWorld(const AppState& state, double sx, double sy) {
    float left = 0.0f, right = 0.0f, bottom = 0.0f, top = 0.0f;
    getOrthoBounds(state, left, right, bottom, top);

    float nx = (state.winWidth > 0) ? static_cast<float>(sx / state.winWidth) : 0.5f;
    float ny = (state.winHeight > 0) ? static_cast<float>(sy / state.winHeight) : 0.5f;
    return {
        left + nx * (right - left),
        top - ny * (top - bottom)
    };
}

void rebuildMesh(AppState& state) {
    state.mesh = buildSplineRibbon(
        state.controlPoints,
        state.ribbonWidth,
        state.subdivisions,
        state.texWidth,
        state.texHeight,
        state.tileUVByArcLength);
}

void updateWindowTitle(AppState& state) {
    if (!state.window) {
        return;
    }
    const char* wireStr = (state.wireframeMode == 0) ? "Off" : (state.wireframeMode == 1 ? "Quads" : "Tris");
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "Catmull-Rom Textured Ribbon | Pts: " << state.controlPoints.size()
        << " | Subdiv: " << state.subdivisions
        << " | Width: " << state.ribbonWidth
        << " | [W]Wire:" << wireStr
        << " [S]Spline:" << (state.showSpline ? "On" : "Off")
        << " [C]Ctrl:" << (state.showControlPoints ? "On" : "Off")
        << " [T]Tex:" << (state.showTexture ? "On" : "Off")
        << " [U]UV:" << (state.tileUVByArcLength ? "Tile" : "0-1")
        << " [R]Reset";
    glfwSetWindowTitle(state.window, oss.str().c_str());
}

void drawFilledCircle(const Vec2& center, float radius, int segments) {
    glBegin(GL_TRIANGLE_FAN);
    glVertex2f(center.x, center.y);
    for (int i = 0; i <= segments; ++i) {
        float angle = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(segments);
        glVertex2f(center.x + radius * std::cos(angle), center.y + radius * std::sin(angle));
    }
    glEnd();
}

void drawCircleOutline(const Vec2& center, float radius, int segments) {
    glBegin(GL_LINE_LOOP);
    for (int i = 0; i < segments; ++i) {
        float angle = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(segments);
        glVertex2f(center.x + radius * std::cos(angle), center.y + radius * std::sin(angle));
    }
    glEnd();
}

void renderGrid(const AppState& state) {
    if (!state.showGrid) {
        return;
    }

    float left = 0.0f, right = 0.0f, bottom = 0.0f, top = 0.0f;
    getOrthoBounds(state, left, right, bottom, top);

    float rawStep = state.camera.viewHeight / 10.0f;
    float pow10 = std::pow(10.0f, std::floor(std::log10(std::max(rawStep, 1e-6f))));
    float norm = rawStep / pow10;
    float step = pow10;
    if (norm >= 5.0f) {
        step = 5.0f * pow10;
    } else if (norm >= 2.0f) {
        step = 2.0f * pow10;
    }

    float startX = std::floor(left / step) * step;
    float startY = std::floor(bottom / step) * step;

    glLineWidth(1.0f);
    glBegin(GL_LINES);
    glColor4f(0.24f, 0.28f, 0.36f, 0.45f);
    for (float x = startX; x <= right + step * 0.5f; x += step) {
        glVertex2f(x, bottom);
        glVertex2f(x, top);
    }
    for (float y = startY; y <= top + step * 0.5f; y += step) {
        glVertex2f(left, y);
        glVertex2f(right, y);
    }

    // Origin axes
    glColor4f(0.45f, 0.52f, 0.65f, 0.65f);
    if (bottom <= 0.0f && top >= 0.0f) {
        glVertex2f(left, 0.0f);
        glVertex2f(right, 0.0f);
    }
    if (left <= 0.0f && right >= 0.0f) {
        glVertex2f(0.0f, bottom);
        glVertex2f(0.0f, top);
    }
    glEnd();
}

void renderScene(const AppState& state) {
    int fbW = 1, fbH = 1;
    glfwGetFramebufferSize(state.window, &fbW, &fbH);
    glViewport(0, 0, fbW, fbH);

    glClearColor(0.09f, 0.11f, 0.15f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    float left = 0.0f, right = 0.0f, bottom = 0.0f, top = 0.0f;
    getOrthoBounds(state, left, right, bottom, top);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(left, right, bottom, top, -1.0, 1.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_LINE_SMOOTH);

    renderGrid(state);

    const auto& verts = state.mesh.vertices;
    const auto& indices = state.mesh.indices;

    // 1. Extruded Ribbon Mesh (Textured or Solid)
    if (!indices.empty()) {
        glEnableClientState(GL_VERTEX_ARRAY);
        glVertexPointer(2, GL_FLOAT, sizeof(Vertex), &verts[0].x);

        if (state.showTexture && state.textureId != 0) {
            glEnable(GL_TEXTURE_2D);
            glBindTexture(GL_TEXTURE_2D, state.textureId);
            glTexParameteri(
                GL_TEXTURE_2D,
                GL_TEXTURE_WRAP_S,
                state.tileUVByArcLength ? GL_REPEAT : GL_CLAMP_TO_EDGE);

            glEnableClientState(GL_TEXTURE_COORD_ARRAY);
            glTexCoordPointer(2, GL_FLOAT, sizeof(Vertex), &verts[0].u);
            glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
        } else {
            glDisable(GL_TEXTURE_2D);
            glColor4f(0.24f, 0.52f, 0.82f, 0.85f);
        }

        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indices.size()), GL_UNSIGNED_INT, indices.data());

        if (state.showTexture && state.textureId != 0) {
            glDisableClientState(GL_TEXTURE_COORD_ARRAY);
            glBindTexture(GL_TEXTURE_2D, 0);
            glDisable(GL_TEXTURE_2D);
        }
        glDisableClientState(GL_VERTEX_ARRAY);
    }

    // 2. Segmented Mesh Wireframe Overlay
    if (state.wireframeMode > 0 && state.mesh.samples.size() >= 2) {
        glLineWidth(1.2f);
        if (state.wireframeMode == 2 && !indices.empty()) {
            // Full triangle wireframe
            glEnableClientState(GL_VERTEX_ARRAY);
            glVertexPointer(2, GL_FLOAT, sizeof(Vertex), &verts[0].x);
            glColor4f(1.0f, 1.0f, 1.0f, 0.55f);
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
            glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indices.size()), GL_UNSIGNED_INT, indices.data());
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            glDisableClientState(GL_VERTEX_ARRAY);
        } else {
            // Clean quad segment overlay: outer rails + cross ribs at every subdivision
            glColor4f(0.95f, 0.98f, 1.0f, 0.55f);
            glBegin(GL_LINE_STRIP);
            for (size_t i = 0; i < state.mesh.samples.size(); ++i) {
                glVertex2f(verts[2 * i].x, verts[2 * i].y);
            }
            glEnd();

            glBegin(GL_LINE_STRIP);
            for (size_t i = 0; i < state.mesh.samples.size(); ++i) {
                glVertex2f(verts[2 * i + 1].x, verts[2 * i + 1].y);
            }
            glEnd();

            glColor4f(0.95f, 0.98f, 1.0f, 0.35f);
            glBegin(GL_LINES);
            for (size_t i = 0; i < state.mesh.samples.size(); ++i) {
                glVertex2f(verts[2 * i].x, verts[2 * i].y);
                glVertex2f(verts[2 * i + 1].x, verts[2 * i + 1].y);
            }
            glEnd();
        }
    }

    // 3. Smooth Catmull-Rom Centerline Spline
    if (state.showSpline && state.mesh.samples.size() >= 2) {
        glLineWidth(2.4f);
        glColor4f(0.15f, 0.92f, 0.88f, 0.95f);
        glBegin(GL_LINE_STRIP);
        for (const SplineSample& s : state.mesh.samples) {
            glVertex2f(s.pos.x, s.pos.y);
        }
        glEnd();
    }

    // 4. Control Polygon & Control Points
    if (state.showControlPoints && !state.controlPoints.empty()) {
        // Faint dashed/thin polyline connecting control points
        glLineWidth(1.2f);
        glColor4f(1.0f, 0.65f, 0.25f, 0.38f);
        glBegin(GL_LINE_STRIP);
        for (const Vec2& cp : state.controlPoints) {
            glVertex2f(cp.x, cp.y);
        }
        glEnd();

        float pixelToWorld = state.camera.viewHeight / std::max(static_cast<float>(state.winHeight), 1.0f);
        float outerRadius = 7.5f * pixelToWorld;
        float innerRadius = 4.5f * pixelToWorld;

        for (size_t i = 0; i < state.controlPoints.size(); ++i) {
            const Vec2& cp = state.controlPoints[i];
            glColor4f(0.08f, 0.10f, 0.14f, 0.95f);
            drawFilledCircle(cp, outerRadius, 24);

            // Highlight start (green) and end (coral) differently from interior control points (amber)
            if (i == 0) {
                glColor4f(0.30f, 0.90f, 0.48f, 1.0f);
            } else if (i + 1 == state.controlPoints.size()) {
                glColor4f(0.98f, 0.38f, 0.42f, 1.0f);
            } else {
                glColor4f(1.0f, 0.72f, 0.20f, 1.0f);
            }
            drawFilledCircle(cp, innerRadius, 24);

            glLineWidth(1.5f);
            glColor4f(1.0f, 1.0f, 1.0f, 0.85f);
            drawCircleOutline(cp, outerRadius, 24);
        }
    }
}

void keyCallback(GLFWwindow* window, int key, int /*scancode*/, int action, int /*mods*/) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) {
        return;
    }
    auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (!state) {
        return;
    }

    float panStep = state->camera.viewHeight * 0.08f;

    switch (key) {
    case GLFW_KEY_ESCAPE:
        glfwSetWindowShouldClose(window, GLFW_TRUE);
        break;
    case GLFW_KEY_LEFT:
        state->camera.center.x -= panStep;
        break;
    case GLFW_KEY_RIGHT:
        state->camera.center.x += panStep;
        break;
    case GLFW_KEY_UP:
        state->camera.center.y += panStep;
        break;
    case GLFW_KEY_DOWN:
        state->camera.center.y -= panStep;
        break;
    case GLFW_KEY_EQUAL:
    case GLFW_KEY_KP_ADD:
    case GLFW_KEY_Z:
        state->camera.viewHeight = std::max(state->camera.viewHeight * 0.85f, 1e-3f);
        break;
    case GLFW_KEY_MINUS:
    case GLFW_KEY_KP_SUBTRACT:
    case GLFW_KEY_X:
        state->camera.viewHeight = std::min(state->camera.viewHeight * 1.18f, 1e6f);
        break;
    case GLFW_KEY_R:
    case GLFW_KEY_HOME:
        if (action == GLFW_PRESS) {
            fitCameraToMesh(*state);
        }
        break;
    case GLFW_KEY_W:
        if (action == GLFW_PRESS) {
            state->wireframeMode = (state->wireframeMode + 1) % 3;
            updateWindowTitle(*state);
        }
        break;
    case GLFW_KEY_S:
        if (action == GLFW_PRESS) {
            state->showSpline = !state->showSpline;
            updateWindowTitle(*state);
        }
        break;
    case GLFW_KEY_C:
        if (action == GLFW_PRESS) {
            state->showControlPoints = !state->showControlPoints;
            updateWindowTitle(*state);
        }
        break;
    case GLFW_KEY_T:
        if (action == GLFW_PRESS) {
            state->showTexture = !state->showTexture;
            updateWindowTitle(*state);
        }
        break;
    case GLFW_KEY_U:
        if (action == GLFW_PRESS) {
            state->tileUVByArcLength = !state->tileUVByArcLength;
            rebuildMesh(*state);
            updateWindowTitle(*state);
        }
        break;
    case GLFW_KEY_G:
        if (action == GLFW_PRESS) {
            state->showGrid = !state->showGrid;
        }
        break;
    case GLFW_KEY_LEFT_BRACKET:
        if (state->subdivisions > 2) {
            state->subdivisions -= 2;
            rebuildMesh(*state);
            updateWindowTitle(*state);
        }
        break;
    case GLFW_KEY_RIGHT_BRACKET:
        if (state->subdivisions < 128) {
            state->subdivisions += 2;
            rebuildMesh(*state);
            updateWindowTitle(*state);
        }
        break;
    default:
        break;
    }
}

void mouseButtonCallback(GLFWwindow* window, int button, int action, int /*mods*/) {
    auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (!state) {
        return;
    }
    if (button == GLFW_MOUSE_BUTTON_LEFT || button == GLFW_MOUSE_BUTTON_MIDDLE) {
        if (action == GLFW_PRESS) {
            state->dragging = true;
            glfwGetCursorPos(window, &state->lastMouseX, &state->lastMouseY);
        } else if (action == GLFW_RELEASE) {
            state->dragging = false;
        }
    }
}

void cursorPosCallback(GLFWwindow* window, double xpos, double ypos) {
    auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (!state || !state->dragging) {
        return;
    }
    Vec2 prevWorld = screenToWorld(*state, state->lastMouseX, state->lastMouseY);
    Vec2 currWorld = screenToWorld(*state, xpos, ypos);
    state->camera.center = state->camera.center + (prevWorld - currWorld);
    state->lastMouseX = xpos;
    state->lastMouseY = ypos;
}

void scrollCallback(GLFWwindow* window, double /*xoffset*/, double yoffset) {
    auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (!state || std::abs(yoffset) < 1e-6) {
        return;
    }

    double mx = 0.0, my = 0.0;
    glfwGetCursorPos(window, &mx, &my);
    Vec2 worldBefore = screenToWorld(*state, mx, my);

    float zoomFactor = std::pow(0.88f, static_cast<float>(yoffset));
    state->camera.viewHeight = std::clamp(state->camera.viewHeight * zoomFactor, 1e-3f, 1e6f);

    Vec2 worldAfter = screenToWorld(*state, mx, my);
    state->camera.center = state->camera.center + (worldBefore - worldAfter);
}

void windowSizeCallback(GLFWwindow* window, int width, int height) {
    auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (!state) {
        return;
    }
    state->winWidth = std::max(width, 1);
    state->winHeight = std::max(height, 1);
}

bool parsePositiveFloat(const std::string& s, float& outVal) {
    try {
        size_t idx = 0;
        float val = std::stof(s, &idx);
        if (idx != s.size() || !std::isfinite(val) || val <= 0.0f) {
            return false;
        }
        outVal = val;
        return true;
    } catch (...) {
        return false;
    }
}

void printUsage(const char* exeName) {
    std::cout << "Usage:\n"
              << "  " << exeName << " <points_file> <texture_file> <width> [--headless-test]\n"
              << "  " << exeName << "   (interactive prompts)\n";
}

void printControls() {
    std::cout << "\nInteractive Controls:\n"
              << "  Mouse Drag (L/M) : Pan view\n"
              << "  Mouse Scroll     : Zoom to cursor\n"
              << "  Arrow Keys       : Pan view\n"
              << "  + / - or Z / X   : Zoom in / out\n"
              << "  R or Home        : Reset camera to fit ribbon\n"
              << "  W                : Cycle wireframe overlay (Quads -> Tris -> Off)\n"
              << "  S                : Toggle smooth Catmull-Rom spline centerline\n"
              << "  C                : Toggle control points & control polygon\n"
              << "  T                : Toggle textured fill vs solid fill\n"
              << "  U                : Toggle UV mapping (Arc-Length Tiled <-> [0,1] Stretch)\n"
              << "  G                : Toggle background grid\n"
              << "  [ / ]            : Decrease / increase spline subdivisions per segment\n"
              << "  Esc              : Quit\n\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::string pointsPath;
    std::string texturePath;
    float width = 0.0f;
    bool headlessTest = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
        if (arg == "--headless-test") {
            headlessTest = true;
        }
    }

    // Filter non-flag positional arguments
    std::vector<std::string> posArgs;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg != "--headless-test") {
            posArgs.push_back(arg);
        }
    }

    if (posArgs.size() >= 3) {
        pointsPath = trimAndUnquote(posArgs[0]);
        texturePath = trimAndUnquote(posArgs[1]);
        if (!parsePositiveFloat(trimAndUnquote(posArgs[2]), width)) {
            std::cerr << "Error: Invalid ribbon width '" << posArgs[2] << "'. Must be a positive number.\n";
            return 1;
        }
    } else if (posArgs.empty()) {
        std::string input;

        std::cout << "Enter path to 2D points file [points.txt]: ";
        std::getline(std::cin, input);
        pointsPath = trimAndUnquote(input);
        if (pointsPath.empty()) {
            pointsPath = "points.txt";
        }

        std::cout << "Enter path to PNG/JPEG texture file [texture.png]: ";
        std::getline(std::cin, input);
        texturePath = trimAndUnquote(input);
        if (texturePath.empty()) {
            texturePath = "texture.png";
        }

        std::cout << "Enter ribbon width [0.6]: ";
        std::getline(std::cin, input);
        input = trimAndUnquote(input);
        if (input.empty()) {
            width = 0.6f;
        } else if (!parsePositiveFloat(input, width)) {
            std::cerr << "Error: Invalid ribbon width '" << input << "'. Must be a positive number.\n";
            return 1;
        }
    } else {
        printUsage(argv[0]);
        return 1;
    }

    AppState state;
    state.ribbonWidth = width;

    std::string errorMsg;
    if (!loadPointsFile(pointsPath, state.controlPoints, errorMsg)) {
        std::cerr << "Error: " << errorMsg << "\n";
        return 1;
    }

    if (!glfwInit()) {
        std::cerr << "Error: Failed to initialize GLFW.\n";
        return 1;
    }

    glfwWindowHint(GLFW_SAMPLES, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);

    if (headlessTest) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    }

    state.window = glfwCreateWindow(state.winWidth, state.winHeight, "Catmull-Rom Textured Ribbon", nullptr, nullptr);
    if (!state.window) {
        std::cerr << "Error: Failed to create GLFW window.\n";
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(state.window);
    glfwSwapInterval(1);
    glfwSetWindowUserPointer(state.window, &state);

    glfwSetKeyCallback(state.window, keyCallback);
    glfwSetMouseButtonCallback(state.window, mouseButtonCallback);
    glfwSetCursorPosCallback(state.window, cursorPosCallback);
    glfwSetScrollCallback(state.window, scrollCallback);
    glfwSetWindowSizeCallback(state.window, windowSizeCallback);

    if (!loadTextureRGBA(texturePath, state.textureId, state.texWidth, state.texHeight, errorMsg)) {
        std::cerr << "Error: " << errorMsg << "\n";
        glfwDestroyWindow(state.window);
        glfwTerminate();
        return 1;
    }

    rebuildMesh(state);
    fitCameraToMesh(state);
    updateWindowTitle(state);

    std::cout << "Loaded " << state.controlPoints.size() << " control points from '" << pointsPath << "'.\n"
              << "Loaded texture '" << texturePath << "' (" << state.texWidth << "x" << state.texHeight << ").\n"
              << "Generated ribbon: " << state.mesh.samples.size() << " spline samples, "
              << (state.mesh.indices.size() / 3) << " triangles, width = " << state.ribbonWidth
              << ", arc length = " << std::fixed << std::setprecision(3) << state.mesh.totalLength << ".\n";
    printControls();

    if (headlessTest) {
        renderScene(state);
        glfwSwapBuffers(state.window);
        GLenum err = glGetError();
        if (err != GL_NO_ERROR) {
            std::cerr << "OpenGL error during headless render check: 0x" << std::hex << err << std::dec << "\n";
            glDeleteTextures(1, &state.textureId);
            glfwDestroyWindow(state.window);
            glfwTerminate();
            return 1;
        }
        std::cout << "Headless render verification passed (GL_NO_ERROR).\n";
        glDeleteTextures(1, &state.textureId);
        glfwDestroyWindow(state.window);
        glfwTerminate();
        return 0;
    }

    while (!glfwWindowShouldClose(state.window)) {
        renderScene(state);
        glfwSwapBuffers(state.window);
        glfwPollEvents();
    }

    if (state.textureId != 0) {
        glDeleteTextures(1, &state.textureId);
    }
    glfwDestroyWindow(state.window);
    glfwTerminate();
    return 0;
}
